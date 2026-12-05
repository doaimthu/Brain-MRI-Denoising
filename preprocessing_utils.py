
import numpy as np


def normalize_image(image):
    """
    Apply the same min-max normalization used in Phase 1.

    Input:
        2D MRI image (NumPy array)

    Output:
        Float32 image normalized to [0, 1]
    """

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("Input must be a 2D grayscale image.")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains NaN or infinite values.")

    min_val = image.min()
    max_val = image.max()

    if max_val > min_val:
        normalized = (
            image - min_val
        ) / (
            max_val - min_val
        )
    else:
        normalized = np.zeros_like(image)

    return normalized.astype(np.float32)
