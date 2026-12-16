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

def equalize_histogram(image):
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Histogram equalization requires an 8-bit grayscale image.")

    histogram = np.bincount(image.ravel(), minlength=256)
    total_pixels = image.size

    equalization_lut = []
    cumulative_sum = 0

    for count in histogram:
        cumulative_sum += count
        s = (cumulative_sum / total_pixels) * 255
        equalization_lut.append(int(s))

    lookup = np.array(equalization_lut, dtype=np.uint8)
    return lookup[image]

def sobel_edges(image):
        if image.dtype != np.uint8:
            raise ValueError("Sobel requires an 8-bit image.")

        if image.ndim == 3 and image.shape[2] in (3, 4):
            rgb = image[..., :3]
            brightness = rgb @ np.array([0.299, 0.587, 0.114])
            image = np.rint(brightness).astype(np.uint8)
        elif image.ndim != 2:
            raise ValueError("Choose a grayscale, RGB, or RGBA image.")

        padded = np.pad(image.astype(float), 1, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))

        kernel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ])
        kernel_y = kernel_x.T

        gx = np.einsum("ijkl,kl->ij", windows, kernel_x)
        gy = np.einsum("ijkl,kl->ij", windows, kernel_y)
        strength = np.hypot(gx, gy)

        strongest = strength.max()
        if strongest == 0:
            return np.zeros_like(image)

        return np.rint(255 * strength / strongest).astype(np.uint8)

def pixelate(image, block_size=8):
    if block_size < 1:
        raise ValueError("Block size must be at least 1.")

    height, width = image.shape[:2]

    # Sample one pixel from the top-left of each block.
    sampled = image[::block_size, ::block_size]

    # Expand each sample back into a square.
    blocks = sampled.repeat(block_size, axis=0)
    blocks = blocks.repeat(block_size, axis=1)

    return blocks[:height, :width]