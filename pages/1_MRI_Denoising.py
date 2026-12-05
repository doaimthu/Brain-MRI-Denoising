import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
from preprocessing_utils import normalize_image

from denoising import (
    add_gaussian_noise,
    apply_gaussian_filter,
    apply_median_filter,
    apply_bilateral_filter,
    apply_frequency_filter,
    calculate_gms,
    evaluate_image
)

from scipy.ndimage import gaussian_filter, median_filter, sobel
from skimage.restoration import denoise_bilateral
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

# st.set_page_config is configured in app.py when using st.navigation.

st.title("MRI Denoising Workspace")

st.markdown(
    "Upload an MRI image, configure noise parameters, "
    "and compare conventional denoising methods."
)

st.caption(
    "Brain MRI Denoising and Edge Preservation | "
    "Interactive Research Demo"
)

st.divider()


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}

.section-heading {
    color: #17324D;
    font-size: 25px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 8px;
}

.section-caption {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 18px;
}

[data-testid="stMetricValue"] {
    color: #087E9B;
    font-weight: 750;
}

.result-box {
    background: #EAF3F9;
    border-left: 4px solid #087E9B;
    padding: 18px;
    border-radius: 8px;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. IMAGE LOADING
# =====================================================

def load_image(uploaded_file):

    if uploaded_file.name.lower().endswith(".npy"):

        image = np.load(uploaded_file)

    else:

        pil_image = Image.open(uploaded_file).convert("L")
        image = np.array(pil_image)

    if image.ndim != 2:
        raise ValueError("Please upload a 2D grayscale MRI image.")

    image = image.astype(np.float32)

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid pixel values.")

    image_min = float(np.min(image))
    image_max = float(np.max(image))

    if image_max <= image_min:
        raise ValueError("The uploaded image has no intensity variation.")

    # Preserve images already normalized to [0, 1].
    # Otherwise apply min-max normalization.
    image = normalize_image(image)
    return image


# =====================================================
# 4. NOISE GENERATION
# =====================================================

def add_gaussian_noise(image, sigma, seed=42):

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    ).astype(np.float32)

    noisy = np.clip(image + noise, 0, 1)

    return noisy.astype(np.float32)


# =====================================================
# 5. DENOISING METHODS
# =====================================================

def apply_gaussian(image):

    result = gaussian_filter(
        image,
        sigma=1.2,
        mode="reflect",
        truncate=4.0
    )

    return np.clip(result, 0, 1)


def apply_median(image):

    result = median_filter(
        image,
        size=3
    )

    return np.clip(result, 0, 1)


def apply_bilateral(image, noise_sigma):

    sigma_color = max(noise_sigma * 1.5, 1e-3)

    result = denoise_bilateral(
        image,
        win_size=5,
        sigma_color=sigma_color,
        sigma_spatial=1.5,
        channel_axis=None
    )

    return np.clip(result, 0, 1)


def apply_fft_lpf(image):

    rows, cols = image.shape

    cutoff = 0.25 * min(rows, cols)

    fy = np.fft.fftfreq(rows)
    fx = np.fft.fftfreq(cols)

    FX, FY = np.meshgrid(fx, fy)

    # Frequency coordinates are in cycles/pixel.
    # Convert the project's cutoff from pixels to cycles/pixel.
    cutoff_frequency = cutoff / min(rows, cols)

    distance_squared = (
        (FX * cols / min(rows, cols)) ** 2
        +
        (FY * rows / min(rows, cols)) ** 2
    )

    transfer = np.exp(
        -distance_squared / (2 * cutoff_frequency**2)
    )

    fft_image = np.fft.fft2(image)

    filtered_fft = fft_image * transfer

    result = np.real(
        np.fft.ifft2(filtered_fft)
    )

    return np.clip(result, 0, 1)


# =====================================================
# 6. METRICS
# =====================================================

def calculate_gms(reference, denoised):

    gx_ref = sobel(reference, axis=1, mode="reflect")
    gy_ref = sobel(reference, axis=0, mode="reflect")

    gx_den = sobel(denoised, axis=1, mode="reflect")
    gy_den = sobel(denoised, axis=0, mode="reflect")

    grad_ref = np.sqrt(gx_ref**2 + gy_ref**2)
    grad_den = np.sqrt(gx_den**2 + gy_den**2)

    C = 0.0026

    gms_map = (
        2 * grad_ref * grad_den + C
    ) / (
        grad_ref**2 + grad_den**2 + C
    )

    return float(np.mean(gms_map))


def evaluate_image(reference, processed):

    psnr = peak_signal_noise_ratio(
        reference,
        processed,
        data_range=1.0
    )

    ssim = structural_similarity(
        reference,
        processed,
        data_range=1.0
    )

    gms = calculate_gms(reference, processed)

    return {
        "PSNR": float(psnr),
        "SSIM": float(ssim),
        "GMS": float(gms)
    }


# =====================================================
# 7. RESULT INTERPRETATION
# =====================================================

def interpret_results(noisy_metrics, filtered_metrics):

    psnr_gain = (
        filtered_metrics["PSNR"] - noisy_metrics["PSNR"]
    )

    ssim_gain = (
        filtered_metrics["SSIM"] - noisy_metrics["SSIM"]
    )

    gms_gain = (
        filtered_metrics["GMS"] - noisy_metrics["GMS"]
    )

    st.markdown("### Overall interpretation")

    if psnr_gain > 0:
        st.success(
            f"**PSNR improved by {psnr_gain:.3f} dB.** "
            "The filtered image has lower pixel-wise reconstruction error "
            "than the noisy image."
        )
    elif psnr_gain < 0:
        st.warning(
            f"**PSNR decreased by {abs(psnr_gain):.3f} dB.** "
            "The filter did not improve pixel-wise reconstruction quality."
        )
    else:
        st.info("PSNR remained unchanged.")

    if ssim_gain > 0:
        st.success(
            f"**SSIM increased by {ssim_gain:.4f}.** "
            "The filtered image has greater structural similarity "
            "to the reference image."
        )
    elif ssim_gain < 0:
        st.warning(
            f"**SSIM decreased by {abs(ssim_gain):.4f}.** "
            "Structural similarity became lower after filtering."
        )
    else:
        st.info("SSIM remained unchanged.")

    if gms_gain > 0:
        st.success(
            f"**GMS increased by {gms_gain:.4f}.** "
            "The gradient magnitudes became more similar to those "
            "of the reference image."
        )
    elif gms_gain < 0:
        st.warning(
            f"**GMS decreased by {abs(gms_gain):.4f}.** "
            "Gradient magnitude similarity became lower after filtering."
        )
    else:
        st.info("GMS remained unchanged.")

    st.markdown("#### What does this mean?")

    improved_metrics = sum([
        psnr_gain > 0,
        ssim_gain > 0,
        gms_gain > 0
    ])

    if improved_metrics == 3:

        st.write(
            "All three evaluation metrics improved compared with "
            "the noisy input. This indicates better pixel-wise "
            "reconstruction, structural similarity, and gradient "
            "magnitude similarity for this image."
        )

    elif improved_metrics == 2:

        st.write(
            "Two of the three metrics improved. The method shows "
            "benefits in multiple aspects of image quality, but "
            "one aspect may have experienced a trade-off."
        )

    elif improved_metrics == 1:

        st.write(
            "Only one metric improved. This suggests that the "
            "filter may favor a particular aspect of image quality "
            "while sacrificing others."
        )

    else:

        st.write(
            "None of the three metrics improved relative to the "
            "noisy input. The selected filter may not be suitable "
            "for this image and noise condition."
        )

    st.info(
        "Important: GMS measures gradient magnitude similarity. "
        "It does not independently prove that all anatomical edges "
        "have been preserved. Visual inspection is also necessary."
    )


    # ==============================================
    # OVERALL TRADE-OFF ANALYSIS
    # ==============================================

    st.markdown("#### Noise Reduction vs. Structure Preservation")

    if psnr_gain > 0 and ssim_gain < 0 and gms_gain > 0:

        st.warning(
            "The filter reduced pixel-wise reconstruction error "
            "and improved gradient magnitude similarity. However, "
            "SSIM decreased, suggesting that structural similarity "
            "was not improved. This may indicate a trade-off between "
            "noise suppression and preservation of image structures. "
            "Visual inspection is recommended to assess possible "
            "blurring of anatomical details."
        )

    elif psnr_gain > 0 and ssim_gain > 0 and gms_gain > 0:

        st.success(
            "All three metrics improved compared with the noisy image. "
            "The filter achieved better pixel-wise reconstruction, "
            "structural similarity, and gradient magnitude similarity."
        )

    elif psnr_gain > 0 and (ssim_gain < 0 or gms_gain < 0):

        st.warning(
            "Pixel-wise reconstruction quality improved, but at least "
            "one structural or gradient-based metric decreased. "
            "This suggests a possible trade-off between noise reduction "
            "and image detail preservation."
        )

    else:

        st.info(
            "The metric changes show mixed performance. "
            "Consider the numerical results together with visual "
            "inspection before determining the effectiveness "
            "of this denoising method."
        )

# =====================================================
# 8. IMAGE DISPLAY FUNCTION
# =====================================================

def display_image(image, title):

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# =====================================================
# 9. SIDEBAR PARAMETERS
# =====================================================

st.sidebar.title("Processing Settings")

st.sidebar.markdown("### Noise Configuration")

noise_sigma = st.sidebar.select_slider(
    "Gaussian noise level (σ)",
    options=[0.05, 0.10, 0.15],
    value=0.10
)

noise_seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999999,
    value=42
)

st.sidebar.divider()

st.sidebar.markdown("### Denoising Method")

method = st.sidebar.selectbox(
    "Select method",
    [
        "Compare All Methods",
        "Gaussian Filter",
        "Median Filter",
        "Bilateral Filter",
        "FFT-LPF"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Filter Parameters")

st.sidebar.caption("Gaussian: sigma = 1.2")

st.sidebar.caption("Median: kernel size = 3 × 3")

st.sidebar.caption(
    f"Bilateral: sigma_color = {noise_sigma * 1.5:.3f}, "
    "sigma_spatial = 1.5"
)

st.sidebar.caption("FFT-LPF: cutoff ratio = 0.25")

st.sidebar.divider()

st.sidebar.caption("Image intensity range: [0, 1]")


# =====================================================
# 10. IMAGE UPLOAD
# =====================================================

st.markdown(
    '<div class="section-heading">1. Upload MRI Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a 2D grayscale MRI image",
    type=["png", "jpg", "jpeg", "npy"],
    help="Supported formats: PNG, JPG, JPEG and NPY."
)


if uploaded_file is None:

    st.info(
        "Please upload a 2D MRI image to begin processing."
    )

    st.markdown("### Supported image formats")

    c1, c2, c3 = st.columns(3)

    c1.markdown("**PNG / JPG**")
    c2.markdown("**NumPy NPY**")
    c3.markdown("**2D grayscale images**")

    st.stop()


# =====================================================
# 11. LOAD IMAGE
# =====================================================

try:

    original = load_image(uploaded_file)

except Exception as error:

    st.error(f"Image loading error: {error}")
    st.stop()


st.success("MRI image loaded successfully.")

st.caption(
    f"Image size: {original.shape[1]} × {original.shape[0]} pixels"
)

st.divider()


# =====================================================
# 12. ORIGINAL IMAGE
# =====================================================

st.markdown(
    '<div class="section-heading">2. Original MRI Image</div>',
    unsafe_allow_html=True
)

original_col1, original_col2 = st.columns([1, 2])

with original_col1:

    display_image(original, "Original MRI")

with original_col2:

    st.markdown("#### Image information")

    st.write(f"**Height:** {original.shape[0]} pixels")

    st.write(f"**Width:** {original.shape[1]} pixels")

    st.write(f"**Minimum intensity:** {original.min():.4f}")

    st.write(f"**Maximum intensity:** {original.max():.4f}")

    st.write("**Intensity range:** [0, 1]")



# =====================================================
# 13. RUN PROCESSING - CALL PHASE 2 ALGORITHMS
# =====================================================

if st.button(
    "Run MRI Denoising",
    type="primary",
    use_container_width=True
):

    with st.spinner("Processing MRI image..."):

        # 1. Generate noisy image
        # Use the Phase 2 add_gaussian_noise function
        noisy = add_gaussian_noise(
            original,
            noise_sigma
        )

        # 2. Connect website options to Phase 2 algorithms
        methods = {
            "Gaussian Filter": lambda: apply_gaussian_filter(noisy),

            "Median Filter": lambda: apply_median_filter(noisy),

            "Bilateral Filter": lambda: apply_bilateral_filter(
                noisy, noise_sigma
            ),

            "FFT-LPF": lambda: apply_frequency_filter(noisy)
        }

        # 3. Select methods
        selected_methods = (
            list(methods.keys())
            if method == "Compare All Methods"
            else [method]
        )

        # 4. Evaluate noisy image
        noisy_metrics = evaluate_image(
            original,
            noisy
        )

        results = {}

        # 5. Run selected Phase 2 filters
        for method_name in selected_methods:

            filtered = methods[method_name]()

            metrics = evaluate_image(
                original,
                filtered
            )

            results[method_name] = {
                "image": filtered,
                "metrics": metrics
            }

        # 6. Save results for display
        st.session_state["mri_result"] = {
            "original": original.copy(),
            "noisy": noisy,
            "noisy_metrics": noisy_metrics,
            "results": results,
            "noise_sigma": noise_sigma,
            "noise_seed": int(noise_seed),
            "method": method
        }

    st.success("Denoising completed!")

# =====================================================
# 14. DISPLAY RESULTS
# =====================================================

if "mri_result" in st.session_state:

    data = st.session_state["mri_result"]

    # Avoid displaying old results for a different uploaded image.
    if not np.array_equal(data["original"], original):

        st.warning(
            "The uploaded image has changed. "
            "Please run denoising again."
        )
        st.stop()

    st.divider()

    st.markdown(
        '<div class="section-heading">4. Denoising Results</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Noise level: σ = {data['noise_sigma']:.2f} | "
        f"Seed: {data['noise_seed']}"
    )

    noisy = data["noisy"]

    # Display noisy image
    st.markdown("#### Noisy MRI")

    display_image(noisy, "MRI with Gaussian Noise")

    # Display each denoising result
    for method_name, result_data in data["results"].items():

        filtered = result_data["image"]
        metrics = result_data["metrics"]

        st.divider()

        st.markdown(f"### {method_name}")

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                noisy,
                "Noisy MRI"
            )

        with col2:

            display_image(
                filtered,
                "Denoised MRI"
            )

        # Metric comparison
        st.markdown("#### Performance Metrics")

        noisy_metrics = data["noisy_metrics"]

        m1, m2, m3 = st.columns(3)

        with m1:

            st.metric(
                "PSNR",
                f"{metrics['PSNR']:.3f} dB",
                delta=f"{metrics['PSNR'] - noisy_metrics['PSNR']:+.3f} dB"
            )

        with m2:

            st.metric(
                "SSIM",
                f"{metrics['SSIM']:.4f}",
                delta=f"{metrics['SSIM'] - noisy_metrics['SSIM']:+.4f}"
            )

        with m3:

            st.metric(
                "GMS",
                f"{metrics['GMS']:.4f}",
                delta=f"{metrics['GMS'] - noisy_metrics['GMS']:+.4f}"
            )

        # Interpretation
        with st.expander(
            f"Interpret {method_name} results",
            expanded=True
        ):

            interpret_results(
                noisy_metrics,
                metrics
            )

        # Download image
        image_buffer = BytesIO()

        output_image = Image.fromarray(
            (filtered * 255).astype(np.uint8)
        )

        output_image.save(
            image_buffer,
            format="PNG"
        )

        st.download_button(
            label=f"Download {method_name} result",
            data=image_buffer.getvalue(),
            file_name=(
                method_name.lower().replace(" ", "_")
                + "_denoised.png"
            ),
            mime="image/png",
            key=f"download_{method_name}"
        )


    # =================================================
    # 15. COMPARISON TABLE
    # =================================================

    if len(data["results"]) > 1:

        st.divider()

        st.markdown(
            '<div class="section-heading">'
            '5. Method Comparison'
            '</div>',
            unsafe_allow_html=True
        )

        rows = []

        for name, result in data["results"].items():

            metrics = result["metrics"]

            rows.append({
                "Method": name,
                "PSNR (dB)": round(metrics["PSNR"], 4),
                "SSIM": round(metrics["SSIM"], 4),
                "GMS": round(metrics["GMS"], 4)
            })

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Metric comparison")

        names = list(data["results"].keys())

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 4)
        )

        metric_names = ["PSNR", "SSIM", "GMS"]

        for ax, metric_name in zip(axes, metric_names):

            values = [
                data["results"][name]["metrics"][metric_name]
                for name in names
            ]

            ax.bar(names, values)

            ax.set_title(metric_name)
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # Best methods by metric
        st.markdown("#### Best-performing method by metric")

        best_psnr = max(
            data["results"],
            key=lambda name: data["results"][name]["metrics"]["PSNR"]
        )

        best_ssim = max(
            data["results"],
            key=lambda name: data["results"][name]["metrics"]["SSIM"]
        )

        best_gms = max(
            data["results"],
            key=lambda name: data["results"][name]["metrics"]["GMS"]
        )

        b1, b2, b3 = st.columns(3)

        b1.success(f"Highest PSNR: {best_psnr}")

        b2.success(f"Highest SSIM: {best_ssim}")

        b3.success(f"Highest GMS: {best_gms}")

        st.info(
            "The highest value for one metric does not necessarily "
            "indicate the best overall denoising method. "
            "Consider all metrics and inspect the images before "
            "drawing conclusions."
        )


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "NeuroVision AI | Brain MRI Denoising and Edge Preservation"
)
