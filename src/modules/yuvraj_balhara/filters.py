import numpy as np


def stretch_contrast(image, low, high):
    if high <= low:
        raise ValueError("High must be greater than low.")

    pixels = image.astype(float)
    scaled = (pixels - low) * 255 / (high - low)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

def sharpen_laplacian(image):
    pixels = image.astype(float)

    # Repeat the edge pixels so every pixel has four neighbors.
    padding = [(1, 1), (1, 1)] + [(0, 0)] * (pixels.ndim - 2)
    padded = np.pad(pixels, padding, mode="edge")

    top = padded[:-2, 1:-1]
    bottom = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]

    sharpened = 5 * pixels - top - bottom - left - right
    return np.clip(sharpened, 0, 255).astype(np.uint8)