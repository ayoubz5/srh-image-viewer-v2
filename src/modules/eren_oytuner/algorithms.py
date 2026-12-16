"""Image processing algorithms for the Eren Oytuner module.

Everything here is written by hand with NumPy only (course requirement).

An image is a matrix A of brightness values: (H, W) for grayscale,
(H, W, 3) for colour. Internally values are scaled to [0, 1]
(0 = black, 1 = white); `to_float` / `from_float` convert to and
from the stored type (e.g. uint8 0-255).
"""
import numpy as np


# ==========================================================================
# Helpers: value range and alpha channel
# ==========================================================================
def dtype_max(dtype) -> float:
    """Largest brightness value for an image type (255 for uint8, 1.0 for floats)."""
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).max)
    return 1.0


def to_float(image: np.ndarray) -> np.ndarray:
    """Convert an image of any type to floats in [0, 1]."""
    return image.astype(np.float64) / dtype_max(image.dtype)


def from_float(image: np.ndarray, dtype) -> np.ndarray:
    """Convert a [0, 1] float image back to `dtype` (clipping and rounding)."""
    image = np.clip(image, 0.0, 1.0) * dtype_max(dtype)
    if np.issubdtype(dtype, np.integer):
        image = np.rint(image)
    return image.astype(dtype)


def split_alpha(image: np.ndarray):
    """Separate an RGBA image into (RGB, alpha). Alpha is None otherwise."""
    if image.ndim == 3 and image.shape[2] == 4:
        return image[..., :3], image[..., 3:]
    return image, None


def merge_alpha(image: np.ndarray, alpha):
    """Re-attach an alpha channel removed by `split_alpha`."""
    if alpha is None:
        return image
    return np.concatenate([image, alpha], axis=2)


# ==========================================================================
# 1. Enhance, step 1: gamma correction  (brighten the dark parts)
# ==========================================================================
def gamma_correction(A: np.ndarray, gamma: float) -> np.ndarray:
    """B = A ** gamma   (applied to every element of the matrix)

    With values in [0, 1]:
      gamma < 1  -> brightens; dark pixels are lifted the most
      gamma = 1  -> no change
      gamma > 1  -> darkens
    Example, gamma = 0.5 (square root):
      0.04 -> 0.20 (5x brighter), 0.25 -> 0.50 (2x), 1.00 -> 1.00 (unchanged)
    Side effect: black turns grey, the image looks washed out -> step 2.
    """
    return A ** gamma


# ==========================================================================
# 1. Enhance, step 2: contrast stretch  (darkest -> black, brightest -> white)
# ==========================================================================
def contrast_stretch(A: np.ndarray, low_pct=0.5, high_pct=99.5) -> np.ndarray:
    """B = (A - low) / (high - low), clipped to [0, 1]

    low  = value that 0.5 % of the pixels are darker than
    high = value that 0.5 % of the pixels are brighter than
    So the darkest pixels become black, the brightest become white and
    everything in between is spread out linearly -> more contrast.
    (Using 0.5 % instead of the single darkest / brightest pixel means a few
    street lamps or dead pixels can't block the stretch.)
    """
    low, high = np.percentile(A, low_pct), np.percentile(A, high_pct)
    if high <= low:  # a flat image has no contrast to stretch
        return A
    return np.clip((A - low) / (high - low), 0.0, 1.0)


def enhance(A: np.ndarray, gamma: float) -> np.ndarray:
    """Pipeline: the output of step 1 is the input of step 2."""
    return contrast_stretch(gamma_correction(A, gamma))


# ==========================================================================
# 2. Old photo: sepia  (a 3 x 3 matrix times every colour pixel)
# ==========================================================================
SEPIA = np.array([[0.393, 0.769, 0.189],   # new R = 0.393 R + 0.769 G + 0.189 B
                  [0.349, 0.686, 0.168],   # new G = 0.349 R + 0.686 G + 0.168 B
                  [0.272, 0.534, 0.131]])  # new B = 0.272 R + 0.534 G + 0.131 B


def sepia(A: np.ndarray) -> np.ndarray:
    """[R', G', B'] = SEPIA @ [R, G, B]   for every pixel

    Each new colour is a mix of the old R, G and B. The rows get smaller from
    top to bottom, so red > green > blue: every pixel turns brown-yellow, like
    an old photograph. Bright values above 1 are clipped to white.
    """
    if not (A.ndim == 3 and A.shape[2] == 3):
        print("Sepia needs a colour image; grayscale image left unchanged.")
        return A
    # (H, W, 3) @ (3, 3) multiplies every pixel's [R, G, B] row by SEPIA^T,
    # which is the same as SEPIA @ [R, G, B] for each pixel.
    return np.clip(A @ SEPIA.T, 0.0, 1.0)
