
import streamlit as st


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NeuroVision",
    page_icon="🧠",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main content width */
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: white;
}

/* Hero section */
/* HERO SECTION */
.hero-title {
    font-size: 46px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 23px;
    font-weight: 600;
    color: #BDECF5;
    margin-top: 12px;
}

.hero-description {
    font-size: 16px;
    color: #E2EDF5;
    line-height: 1.8;
    margin-top: 20px;
}

/* Section headings */
.section-heading {
    color: #17324D;
    font-size: 27px;
    font-weight: 750;
    margin-top: 30px;
    margin-bottom: 5px;
}

.section-subheading {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 18px;
}

/* Card styling */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border: 1px solid #E2EAF2;
    border-radius: 14px;
}

/* Card text */
.info-card,
.info-card h3,
.info-card p,
.info-card li {
    color: #243447 !important;
}

/* Metric cards */
.metric-card,
.metric-card p,
.metric-card h2 {
    color: #243447 !important;
}

/* Section descriptions */
.section-description {
    color: #64748b !important;
}

/* Metric styling */
[data-testid="stMetricValue"] {
    color: #087E9B;
    font-weight: 800;
}

/* Buttons */
.stButton button,
.stLinkButton a {
    border-radius: 9px;
    font-weight: 600;
}

/* Footer */
.footer-text {
    color: #8293A5;
    font-size: 12px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)



# =====================================================
# 3. HERO SECTION
# =====================================================

st.html("""
<div style="
    background: linear-gradient(
        120deg,
        #102A43 0%,
        #164E70 65%,
        #087E9B 100%
    );
    padding: 55px 48px;
    border-radius: 20px;
    margin-bottom: 35px;
    box-shadow: 0 8px 25px rgba(16,42,67,0.12);
">

    <div style="
        color: #73D5E8;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 18px;
    ">
        MEDICAL IMAGE PROCESSING · FINAL PROJECT DEMO OF GROUP 2
    </div>

    <div style="
        color: #FFFFFF;
        font-size: 46px;
        font-weight: 800;
        line-height: 1.2;
    ">
        NeuroVision
    </div>

    <div style="
        color: #BDECF5;
        font-size: 23px;
        font-weight: 600;
        margin-top: 12px;
    ">
        Brain MRI Denoising and Edge Preservation
    </div>

    <div style="
        color: #E2EDF5;
        font-size: 16px;
        line-height: 1.8;
        margin-top: 20px;
        max-width: 750px;
    ">
        An interactive platform for exploring MRI noise
        reduction, comparing conventional denoising algorithms,
        and evaluating image quality and gradient preservation.
    </div>

</div>
""")

# =====================================================
# 4. ABOUT THE PROJECT
# =====================================================

st.markdown(
    '<div class="section-heading">About the Project</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Understanding the role of denoising in brain MRI image processing.'
    '</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([1.3, 1], gap="large")

with col1:

    with st.container(border=True):

        st.markdown("### 🧠 Why MRI Denoising?")

        st.write(
            "Noise can reduce the quality of Magnetic Resonance "
            "Imaging (MRI) and make anatomical structures more "
            "difficult to distinguish."
        )

        st.write(
            "Image denoising aims to suppress unwanted intensity "
            "variations while maintaining important structural "
            "information, particularly tissue boundaries and "
            "anatomical details."
        )

        st.write(
            "This project investigates four conventional "
            "denoising methods under different simulated "
            "Gaussian noise levels."
        )


with col2:

    with st.container(border=True):

        st.markdown("### 🎯 Research Objectives")

        st.write("**01.** Evaluate noise reduction performance.")

        st.write("**02.** Compare four conventional filtering methods.")

        st.write(
            "**03.** Investigate structural and gradient preservation."
        )

        st.write(
            "**04.** Analyze performance under different noise levels."
        )


# =====================================================
# 5. PROJECT OVERVIEW
# =====================================================

st.markdown(
    '<div class="section-heading">Project Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Experimental configuration used in this study.'
    '</div>',
    unsafe_allow_html=True
)

stat1, stat2, stat3, stat4 = st.columns(4)

with stat1:
    with st.container(border=True):
        st.metric("MRI Slices", "25")

with stat2:
    with st.container(border=True):
        st.metric("Subjects", "5")

with stat3:
    with st.container(border=True):
        st.metric("Denoising Methods", "4")

with stat4:
    with st.container(border=True):
        st.metric("Noise Levels", "3")



# =====================================================
# 6. DENOISING METHODS
# =====================================================

st.markdown(
    '<div class="section-heading">Denoising Methods</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Four conventional filtering approaches implemented in this project.'
    '</div>',
    unsafe_allow_html=True
)

method1, method2, method3, method4 = st.columns(4, gap="medium")


with method1:
    with st.container(border=True):
        st.markdown("### 01")
        st.markdown("#### Gaussian Filter")

        st.write(
            "Uses Gaussian smoothing to reduce high-frequency "
            "intensity variations. It may also blur image boundaries."
        )

        st.caption("Implementation: SciPy")

        st.link_button(
            "View documentation ↗",
            "https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html",
            use_container_width=True
        )


with method2:
    with st.container(border=True):
        st.markdown("### 02")
        st.markdown("#### Median Filter")

        st.write(
            "Replaces each pixel with the median value of its "
            "local neighborhood to suppress noise."
        )

        st.caption("Implementation: SciPy")

        st.link_button(
            "View documentation ↗",
            "https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html",
            use_container_width=True
        )


with method3:
    with st.container(border=True):
        st.markdown("### 03")
        st.markdown("#### Bilateral Filter")

        st.write(
            "Combines spatial proximity and intensity similarity "
            "to perform edge-aware smoothing."
        )

        st.caption("Implementation: scikit-image")

        st.link_button(
            "View documentation ↗",
            "https://scikit-image.org/docs/stable/api/skimage.restoration.html#skimage.restoration.denoise_bilateral",
            use_container_width=True
        )


with method4:
    with st.container(border=True):
        st.markdown("### 04")
        st.markdown("#### FFT-LPF")

        st.write(
            "Uses a Gaussian low-pass filter in the frequency "
            "domain to attenuate high-frequency components."
        )

        st.caption("Implementation: NumPy FFT")

        st.link_button(
            "View documentation ↗",
            "https://numpy.org/doc/stable/reference/routines.fft.html",
            use_container_width=True
        )


# =====================================================
# 7. PERFORMANCE EVALUATION
# =====================================================

st.markdown(
    '<div class="section-heading">Performance Evaluation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Three complementary metrics are used to evaluate denoising performance.'
    '</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3, gap="medium")


# PSNR
with metric1:
    with st.container(border=True):

        st.markdown("## PSNR")

        st.markdown("**Peak Signal-to-Noise Ratio**")

        st.write(
            "Measures pixel-wise reconstruction quality. "
            "Higher values generally indicate lower reconstruction error."
        )

        st.caption("Reference: MathWorks")

        st.link_button(
            "Learn about PSNR ↗",
            "https://www.mathworks.com/help/images/ref/psnr.html",
            use_container_width=True
        )


# SSIM
with metric2:
    with st.container(border=True):

        st.markdown("## SSIM")

        st.markdown("**Structural Similarity Index Measure**")

        st.write(
            "Evaluates image similarity based on luminance, "
            "contrast, and structural information."
        )

        st.caption("Reference: Wang et al. (2004)")

        st.link_button(
            label="Learn about SSIM ↗",
            url="https://www.mathworks.com/help/images/ref/ssim.html",
            use_container_width=True
)
# =====================================================
# 7. PERFORMANCE EVALUATION
# =====================================================

st.markdown(
    '<div class="section-heading">Performance Evaluation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Three complementary metrics are used to evaluate denoising performance.'
    '</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3, gap="medium")


# PSNR
with metric1:
    with st.container(border=True):

        st.markdown("## PSNR")

        st.markdown("**Peak Signal-to-Noise Ratio**")

        st.write(
            "Measures pixel-wise reconstruction quality. "
            "Higher values generally indicate lower reconstruction error."
        )

        st.caption("Reference: MathWorks")

        st.link_button(
            "Learn about PSNR ↗",
            url="https://www.mathworks.com/help/images/ref/psnr.html",
            use_container_width=True
        )


# SSIM
with metric2:
    with st.container(border=True):

        st.markdown("## SSIM")
        st.markdown("**Structural Similarity Index Measure**")

        st.write(
            "Evaluates image similarity based on luminance, "
            "contrast, and structural information."
        )

        st.caption("Reference: MathWorks")

        st.link_button(
            "Learn about SSIM ↗",
            url="https://www.mathworks.com/help/images/ref/ssim.html",
            use_container_width=True
        )

# GMS
with metric3:
    with st.container(border=True):

        st.markdown("## GMS")

        st.markdown("**Gradient Magnitude Similarity**")

        st.write(
            "Measures similarity between reference and denoised "
            "image gradient magnitudes."
        )

        st.caption("Reference: MathWorks")

        st.link_button(
            "Learn about GMS ↗",
            url="https://www.mathworks.com/help/images/ref/ssim.html",
            use_container_width=True
        )

# =====================================================
# 8. PROCESSING WORKFLOW
# =====================================================

st.markdown(
    '<div class="section-heading">How It Works</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subheading">'
    'Explore the image processing workflow step by step.'
    '</div>',
    unsafe_allow_html=True
)

step1, step2, step3, step4 = st.columns(4, gap="medium")

with step1:
    with st.container(border=True):
        st.markdown("### 01")
        st.markdown("**Upload MRI**")
        st.caption("Select a 2D MRI image.")

with step2:
    with st.container(border=True):
        st.markdown("### 02")
        st.markdown("**Add Noise**")
        st.caption("Configure Gaussian noise.")

with step3:
    with st.container(border=True):
        st.markdown("### 03")
        st.markdown("**Denoise**")
        st.caption("Apply a selected filtering method.")

with step4:
    with st.container(border=True):
        st.markdown("### 04")
        st.markdown("**Evaluate**")
        st.caption("Compare images and performance metrics.")


# =====================================================
# 9. CALL TO ACTION
# =====================================================

st.markdown("")

with st.container(border=True):

    st.markdown("## Ready to explore MRI denoising?")

    st.write(
        "Start processing an MRI image and compare the "
        "performance of different denoising methods."
    )

    st.page_link(
        "pages/1_MRI_Denoising.py",
        label="Open MRI Denoising Workspace",
        icon="🧠",
        use_container_width=True
    )

# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        <b>NEUROVISION</b><br>
        Brain MRI Denoising and Edge Preservation<br>
        Medical Image Processing Research Project
    </div>
    """,
    unsafe_allow_html=True
)