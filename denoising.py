import os
import csv
import glob
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg") #lưu png 
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, median_filter, sobel
from skimage.restoration import denoise_bilateral
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SLICE_DIR = os.path.join(OUTPUT_DIR, "normalized_slices")

FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures", "phase2_improved")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")
NOISY_DIR = os.path.join(OUTPUT_DIR, "noisy_images_phase2")
FILTERED_DIR = os.path.join(OUTPUT_DIR, "filtered_images_phase2")


NOISE_LEVELS = [0.05, 0.10, 0.15]
RANDOM_SEED = 42

GAUSSIAN_SIGMA = 1.2 #độ rộng của Gaussian kernel
MEDIAN_SIZE = 3 #size neighborhood window

# Bilateral filter parameters
BILATERAL_SIGMA_COLOR_FACTOR = 1.5
BILATERAL_SIGMA_SPATIAL = 1.5
BILATERAL_WIN_SIZE = 5

# Frequency-domain filter
FFT_CUTOFF_RATIO = 0.25
SAVE_INDIVIDUAL_IMAGES = True


# ============================================================
# 2. DATASET LOADER (OPTIONAL: ONLY USED FOR PHASE 2 RESEARCH)
# ============================================================

def load_dataset_slices(slice_dir=SLICE_DIR):
    """Load normalized 2D MRI slices from the Phase 1 dataset."""
    slice_paths = sorted(
        glob.glob(os.path.join(slice_dir, "slice_*.npy"))
    )

    if not slice_paths:
        raise FileNotFoundError(
            f"No .npy MRI slices found in: {slice_dir}. "
            "This dataset is only required for the Phase 2 research "
            "experiment. Uploaded images can be processed without it."
        )

    clean_slices = []
    slice_names = []

    for path in slice_paths:
        image = np.load(path).astype(np.float32)

        if image.ndim != 2:
            warnings.warn(
                f"Skipping {os.path.basename(path)}: expected a 2D image."
            )
            continue

        if not np.all(np.isfinite(image)):
            warnings.warn(
                f"Skipping {os.path.basename(path)}: non-finite values found."
            )
            continue

        min_val = float(image.min())
        max_val = float(image.max())

        if min_val < 0.0 or max_val > 1.0:
            raise ValueError(
                f"{os.path.basename(path)} is outside [0,1]: "
                f"min={min_val:.5f}, max={max_val:.5f}"
            )

        clean_slices.append(image)
        slice_names.append(os.path.basename(path))

    if not clean_slices:
        raise ValueError("No valid normalized 2D MRI slices were loaded.")

    return clean_slices, slice_names



# ============================================================
# 3. NOISE AND FILTER FUNCTIONS
# ============================================================

def add_gaussian_noise(image, sigma, rng):
    """Add zero-mean Gaussian noise and clip to [0,1]."""

    noise = rng.normal(
        0.0,
        sigma,
        size=image.shape
    ).astype(np.float32)

    return np.clip(
        image + noise,
        0.0,
        1.0
    ).astype(np.float32)

def apply_gaussian_filter(noisy_img):

    result = gaussian_filter(
        noisy_img,
        sigma=GAUSSIAN_SIGMA,
        mode="reflect",
        truncate=4.0
    )

    return np.clip(
        result, 0.0, 1.0
    ).astype(np.float32)

def apply_median_filter(noisy_img):

    result = median_filter(
        noisy_img,
        size=MEDIAN_SIZE
    )

    return np.clip(
        result, 0.0, 1.0
    ).astype(np.float32)

def apply_bilateral_filter(noisy_img, noise_sigma):
    """
    Bilateral filter with noise-dependent sigma_color.
    Parameters are initial settings, not optimized values.
    """

    sigma_color = max(
        noise_sigma * BILATERAL_SIGMA_COLOR_FACTOR,
        1e-3
    )

    result = denoise_bilateral(
        noisy_img,
        win_size=BILATERAL_WIN_SIZE,
        sigma_color=sigma_color,
        sigma_spatial=BILATERAL_SIGMA_SPATIAL,
        channel_axis=None
    )

    return np.clip(
        result, 0.0, 1.0
    ).astype(np.float32)


#Tự xây dựng từ NumPy -> check kỹ
def apply_frequency_filter(noisy_img):
    """
    Gaussian low-pass filtering in the 2D frequency domain.
    """

    rows, cols = noisy_img.shape

    crow = rows // 2
    ccol = cols // 2

    spectrum = np.fft.fftshift(
        np.fft.fft2(noisy_img)
    )

    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol

    U, V = np.meshgrid(
        u, v, indexing="ij"
    )

    distance_squared = U**2 + V**2

    cutoff = FFT_CUTOFF_RATIO * min(rows, cols)

    transfer = np.exp(
        -distance_squared / (2.0 * cutoff**2)
    )

    filtered_spectrum = spectrum * transfer

    result = np.real(
        np.fft.ifft2(
            np.fft.ifftshift(filtered_spectrum)
        )
    )

    return np.clip(
        result, 0.0, 1.0
    ).astype(np.float32)


# ============================================================
# 4. METRICS: PSNR, SSIM AND GMS
# ============================================================

def calculate_gms(clean_img, result_img, constant=0.0026):
    """
    Mean Gradient Magnitude Similarity.
    Values closer to 1 indicate more similar gradient structure.
    """

    clean_x = sobel(
        clean_img, axis=1, mode="reflect"
    )
    clean_y = sobel(
        clean_img, axis=0, mode="reflect"
    )

    result_x = sobel(
        result_img, axis=1, mode="reflect"
    )
    result_y = sobel(
        result_img, axis=0, mode="reflect"
    )

    grad_clean = np.sqrt(
        clean_x**2 + clean_y**2
    )

    grad_result = np.sqrt(
        result_x**2 + result_y**2
    )

    gms_map = (
        2.0 * grad_clean * grad_result + constant
    ) / (
        grad_clean**2 + grad_result**2 + constant
    )

    return float(np.mean(gms_map))


def evaluate_image(clean_img, result_img):

    psnr = peak_signal_noise_ratio(
        clean_img,
        result_img,
        data_range=1.0
    )

    ssim = structural_similarity(
        clean_img,
        result_img,
        data_range=1.0
    )

    gms = calculate_gms(
        clean_img,
        result_img
    )

    return {
        "PSNR": float(psnr),
        "SSIM": float(ssim),
        "GMS": float(gms)
    }


# ============================================================
# 5. PROCESS AN EXTERNAL / USER-UPLOADED IMAGE (WEB APP)
# ============================================================

def normalize_input_image(image):
    """Validate and min-max normalize a 2D grayscale image to [0, 1]."""
    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("Input must be a 2D grayscale image.")
    if image.size == 0:
        raise ValueError("Input image is empty.")
    if not np.all(np.isfinite(image)):
        raise ValueError("Input image contains NaN or infinite values.")

    image_min = float(image.min())
    image_max = float(image.max())

    if image_max > image_min:
        image = (image - image_min) / (image_max - image_min)
    else:
        image = np.zeros_like(image, dtype=np.float32)

    return image.astype(np.float32)


def process_external_image(image, noise_sigma=0.10, random_seed=42):
    """
    Process one uploaded 2D grayscale image.

    Returns:
        {
            "Original": normalized input,
            "Noisy": noisy input,
            "Results": dict of baseline + four filters,
            "Metrics": dict of PSNR, SSIM and GMS for each result,
            "Noise sigma": selected noise level
        }

    Metrics compare each result with the normalized uploaded image.
    """
    if not isinstance(noise_sigma, (int, float)) or not 0 <= noise_sigma <= 1:
        raise ValueError("noise_sigma must be between 0 and 1.")

    clean_img = normalize_input_image(image)
    rng = np.random.default_rng(random_seed)
    noisy_img = add_gaussian_noise(clean_img, float(noise_sigma), rng)

    results = {
        "Noisy (Baseline)": noisy_img,
        "Gaussian": apply_gaussian_filter(noisy_img),
        "Median": apply_median_filter(noisy_img),
        "Bilateral": apply_bilateral_filter(noisy_img, float(noise_sigma)),
        "Frequency (FFT-LPF)": apply_frequency_filter(noisy_img),
    }

    metrics = {
        method_name: evaluate_image(clean_img, result)
        for method_name, result in results.items()
    }

    return {
        "Original": clean_img,
        "Noisy": noisy_img,
        "Results": results,
        "Metrics": metrics,
        "Noise sigma": float(noise_sigma),
    }


# ============================================================
# 6. RUN THE FULL PHASE 2 RESEARCH EXPERIMENT (OPTIONAL)
# ============================================================

def run_phase2_experiment(clean_slices=None, slice_names=None):
    """
    Run the original Phase 2 experiment on the normalized dataset.
    Dataset loading happens only when this function is called.
    """
    if clean_slices is None:
        clean_slices, slice_names = load_dataset_slices()

    if slice_names is None or len(slice_names) != len(clean_slices):
        raise ValueError("slice_names must match the number of clean_slices.")

    clean_slices = [normalize_input_image(img) for img in clean_slices]

    for folder in [FIGURE_DIR, METRICS_DIR, NOISY_DIR, FILTERED_DIR]:
        os.makedirs(folder, exist_ok=True)



    # 5. RUN EXPERIMENT
    # ============================================================

    method_order = [
        "Noisy (Baseline)",
        "Gaussian",
        "Median",
        "Bilateral",
        "Frequency (FFT-LPF)"
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    records = []

    grouped_scores = {
        (sigma, method): {
            "PSNR": [],
            "SSIM": [],
            "GMS": []
        }
        for sigma in NOISE_LEVELS
        for method in method_order
    }

    sample_idx = len(clean_slices) // 2

    sample_results = {}

    print("\nRunning denoising experiment...")

    for sigma in NOISE_LEVELS:

        print(f"\nProcessing sigma = {sigma:.2f}...")

        for idx, clean_img in enumerate(clean_slices):

            # Same noisy image is used for all four filters
            noisy_img = add_gaussian_noise(
                clean_img,
                sigma,
                rng
            )

            methods = {

                "Noisy (Baseline)": noisy_img,

                "Gaussian": apply_gaussian_filter(
                    noisy_img
                ),

                "Median": apply_median_filter(
                    noisy_img
                ),

                "Bilateral": apply_bilateral_filter(
                    noisy_img,
                    sigma
                ),

                "Frequency (FFT-LPF)": apply_frequency_filter(
                    noisy_img
                )
            }

            if idx == sample_idx:

                sample_results[sigma] = {
                    "Clean": clean_img,
                    **methods
                }

            # Save individual images
            if SAVE_INDIVIDUAL_IMAGES:

                stem = os.path.splitext(
                    slice_names[idx]
                )[0]

                noisy_path = os.path.join(
                    NOISY_DIR,
                    f"{stem}_sigma_{sigma:.2f}.npy"
                )

                np.save(
                    noisy_path,
                    noisy_img
                )

                for method_name in method_order[1:]:

                    safe_name = (
                        method_name.lower()
                        .replace(" ", "_")
                        .replace("(", "")
                        .replace(")", "")
                    )

                    output_path = os.path.join(
                        FILTERED_DIR,
                        f"{stem}_sigma_{sigma:.2f}_{safe_name}.npy"
                    )

                    np.save(
                        output_path,
                        methods[method_name]
                    )

            # Calculate metrics
            for method_name in method_order:

                scores = evaluate_image(
                    clean_img,
                    methods[method_name]
                )

                records.append([
                    slice_names[idx],
                    sigma,
                    method_name,
                    scores["PSNR"],
                    scores["SSIM"],
                    scores["GMS"]
                ])

                for metric in ["PSNR", "SSIM", "GMS"]:

                    grouped_scores[
                        (sigma, method_name)
                    ][metric].append(
                        scores[metric]
                    )

    # ============================================================
    # 6. SAVE PER-SLICE METRICS AND SUMMARY
    # ============================================================

    all_metrics_path = os.path.join(
        METRICS_DIR,
        "denoising_all_metrics.csv"
    )

    with open(
        all_metrics_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "slice",
            "noise_sigma",
            "method",
            "PSNR_dB",
            "SSIM",
            "GMS"
        ])

        writer.writerows(records)

    summary_stats = {}
    summary_rows = []

    print("\n" + "=" * 100)

    print("SUMMARY RESULTS (MEAN ± SD ACROSS SLICES)")

    print("=" * 100)

    print(
        f"{'Sigma':<8} | {'Method':<22} | "
        f"{'PSNR (dB)':<18} | "
        f"{'SSIM':<18} | {'GMS':<18}"
    )

    print("-" * 100)

    for sigma in NOISE_LEVELS:

        for method_name in method_order:

            stats = {}

            for metric in ["PSNR", "SSIM", "GMS"]:

                values = np.asarray(
                    grouped_scores[
                        (sigma, method_name)
                    ][metric],
                    dtype=np.float64
                )

                stats[metric] = {

                    "mean": float(
                        np.mean(values)
                    ),

                    "std": float(
                        np.std(values, ddof=1)
                    ) if len(values) > 1 else 0.0
                }

            summary_stats[
                (sigma, method_name)
            ] = stats

            p = stats["PSNR"]
            s = stats["SSIM"]
            g = stats["GMS"]

            summary_rows.append([

                sigma,
                method_name,

                p["mean"],
                p["std"],

                s["mean"],
                s["std"],

                g["mean"],
                g["std"]

            ])

            print(
                f"{sigma:<8.2f} | "
                f"{method_name:<22} | "
                f"{p['mean']:>6.2f} ± {p['std']:<6.2f} | "
                f"{s['mean']:>6.4f} ± {s['std']:<7.4f} | "
                f"{g['mean']:>6.4f} ± {g['std']:<7.4f}"
            )

    summary_path = os.path.join(
        METRICS_DIR,
        "denoising_summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "noise_sigma",
            "method",
            "PSNR_mean",
            "PSNR_std",
            "SSIM_mean",
            "SSIM_std",
            "GMS_mean",
            "GMS_std"
        ])

        writer.writerows(summary_rows)

    # ============================================================
    # 7. VISUAL COMPARISON
    # ============================================================

    cols_order = ["Clean"] + method_order

    fig, axes = plt.subplots(
        len(NOISE_LEVELS),
        len(cols_order),
        figsize=(21, 10),
        squeeze=False
    )

    for row_idx, sigma in enumerate(NOISE_LEVELS):

        for col_idx, method_name in enumerate(cols_order):

            img = sample_results[sigma][method_name]

            ax = axes[row_idx, col_idx]

            ax.imshow(
                img.T,
                cmap="gray",
                origin="lower",
                vmin=0,
                vmax=1
            )

            if method_name == "Clean":

                title = "Clean Ground Truth"

            else:

                scores = evaluate_image(
                    sample_results[sigma]["Clean"],
                    img
                )

                title = (
                    f"{method_name}\n"
                    f"PSNR: {scores['PSNR']:.2f} dB\n"
                    f"SSIM: {scores['SSIM']:.3f}"
                )

            ax.set_title(
                title,
                fontsize=8
            )

            ax.axis("off")

        axes[row_idx, 0].set_ylabel(
            f"Noise σ={sigma:.2f}",
            fontsize=10,
            rotation=90,
            labelpad=12
        )


    fig.suptitle(
        "Brain MRI Denoising: Visual Comparison",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    comparison_path = os.path.join(
        FIGURE_DIR,
        "denoising_visual_comparison.png"
    )

    plt.savefig(
        comparison_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ============================================================
    # 8. GRADIENT / EDGE VISUALIZATION
    # ============================================================

    fig, axes = plt.subplots(
        2,
        len(cols_order),
        figsize=(21, 8),
        squeeze=False
    )

    for row_idx, sigma in enumerate([0.10, 0.15]):

        for col_idx, method_name in enumerate(cols_order):

            img = sample_results[sigma][method_name]

            gx = sobel(
                img, axis=1, mode="reflect"
            )

            gy = sobel(
                img, axis=0, mode="reflect"
            )

            gradient = np.sqrt(
                gx**2 + gy**2
            )

            axes[row_idx, col_idx].imshow(
                gradient.T,
                cmap="gray",
                origin="lower"
            )

            axes[row_idx, col_idx].set_title(
                f"{method_name}\nGradient magnitude",
                fontsize=8
            )

            axes[row_idx, col_idx].axis("off")

        axes[row_idx, 0].set_ylabel(
            f"Noise σ={sigma:.2f}",
            fontsize=10,
            rotation=90,
            labelpad=12
        )

    fig.suptitle(
        "Gradient / Edge Structure Comparison",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    edge_path = os.path.join(
        FIGURE_DIR,
        "gradient_edge_comparison.png"
    )

    plt.savefig(
        edge_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ============================================================
    # 9. METRIC BAR CHARTS WITH STANDARD DEVIATION
    # ============================================================

    metric_names = [
        "PSNR",
        "SSIM",
        "GMS"
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 5)
    )

    x = np.arange(len(NOISE_LEVELS))

    bar_width = 0.15

    for metric_idx, metric_name in enumerate(metric_names):

        ax = axes[metric_idx]

        for method_idx, method_name in enumerate(method_order):

            offset = (
                method_idx - (len(method_order) - 1) / 2
            ) * bar_width

            means = [

                summary_stats[
                    (sigma, method_name)
                ][metric_name]["mean"]

                for sigma in NOISE_LEVELS
            ]

            stds = [

                summary_stats[
                    (sigma, method_name)
                ][metric_name]["std"]

                for sigma in NOISE_LEVELS
            ]

            ax.bar(
                x + offset,
                means,
                width=bar_width,
                yerr=stds,
                capsize=2,
                label=method_name
            )

        ax.set_title(
            f"Mean {metric_name} across noise levels"
        )

        ax.set_xlabel(
            "Gaussian noise σ"
        )

        ax.set_xticks(x)

        ax.set_xticklabels([
            f"{s:.2f}" for s in NOISE_LEVELS
        ])

        ax.set_ylabel(
            "PSNR (dB)" if metric_name == "PSNR"
            else metric_name
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

    axes[-1].legend(
        title="Method",
        fontsize=8,
        loc="best"
    )

    plt.tight_layout()

    chart_path = os.path.join(
        FIGURE_DIR,
        "metrics_comparison.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ============================================================
    # 10. BEST METHOD SUMMARY
    # ============================================================

    print("\nBEST METHOD BY METRIC")

    print("-" * 72)

    for sigma in NOISE_LEVELS:

        print(f"\nNoise sigma = {sigma:.2f}")

        for metric in metric_names:

            best_method = max(
                method_order,
                key=lambda m: summary_stats[
                    (sigma, m)
                ][metric]["mean"]
            )

            best_value = summary_stats[
                (sigma, best_method)
            ][metric]["mean"]

            print(
                f"  Best {metric}: "
                f"{best_method} ({best_value:.4f})"
            )


    # ============================================================
    # 11. COMPLETION
    # ============================================================

    print("\n" + "=" * 72)
    print("PHASE 2 COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print("Per-slice metrics:", all_metrics_path)
    print("Summary metrics:", summary_path)
    print("Visual comparison:", comparison_path)
    print("Gradient figures:", edge_path)
    print("Metric charts:", chart_path)
    print("Noisy images:", NOISY_DIR)
    print("Filtered images:", FILTERED_DIR)
    print("\nGMS is supplementary; inspect anatomical edges visually as well.")



if __name__ == "__main__":
    run_phase2_experiment()

