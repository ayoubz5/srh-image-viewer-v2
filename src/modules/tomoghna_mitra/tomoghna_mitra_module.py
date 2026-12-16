
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
)
from PySide6.QtCore import Signal

import numpy as np
import imageio
import skimage.filters
import skimage.morphology

from skimage.color import rgb2gray
from scipy.ndimage import convolve
from modules.i_image_module import IImageModule

# PARAMETER WIDGETS

class BaseParamsWidget(QWidget):

    def get_params(self) -> dict:
        raise NotImplementedError


class NoParamsWidget(BaseParamsWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)

        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")

        layout.addWidget(label)
        layout.addStretch()

    def get_params(self):
        return {}


class NumericParamsWidget(BaseParamsWidget):

    parameters = []

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        self.inputs = {}

        for label, key, low, high, default, step in self.parameters:

            layout.addWidget(QLabel(label))

            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setValue(default)

            self.inputs[key] = spin
            layout.addWidget(spin)

        layout.addStretch()

    def get_params(self):
        return {
            key: spin.value()
            for key, spin in self.inputs.items()
        }

# ORIGINAL TRANSFORMATION WIDGETS

class GaussianParamsWidget(NumericParamsWidget):

    parameters = [
        ("Sigma (Standard Deviation):", "sigma", 0.1, 25, 1, 0.1)
    ]


class PowerLawParamsWidget(NumericParamsWidget):

    parameters = [
        ("Gamma:", "gamma", 0.01, 5, 1, 0.1)
    ]


class ConvolutionParamsWidget(BaseParamsWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("3x3 Kernel:"))

        grid = QGridLayout()
        self.kernel_inputs = []

        for r in range(3):
            row = []

            for c in range(3):

                spin = QDoubleSpinBox()
                spin.setRange(-100, 100)
                spin.setValue(1 if r == c == 1 else 0)

                grid.addWidget(spin, r, c)
                row.append(spin)

            self.kernel_inputs.append(row)

        layout.addLayout(grid)

    def get_params(self):

        return {
            "kernel": np.array([
                [s.value() for s in row]
                for row in self.kernel_inputs
            ])
        }

# CUSTOM LIGHTING WIDGETS

class VolumetricLightParamsWidget(NumericParamsWidget):

    parameters = [
        ("Light Position X", "light_x", 0, 1, 0.75, 0.01),
        ("Light Position Y", "light_y", 0, 1, 0.05, 0.01),
        ("Light Intensity", "intensity", 0, 3, 1.2, 0.05),
        ("Ray Length", "density", 0.1, 1, 0.9, 0.01),
        ("Light Decay", "decay", 0.8, 1, 0.97, 0.01),
        ("Brightness Threshold", "threshold", 0, 1, 0.65, 0.05)
    ]


class NeonBloomParamsWidget(NumericParamsWidget):

    parameters = [
        ("Neon Intensity", "neon_intensity", 0, 1, 1.0, 0.05),
        ("Bloom Strength", "bloom_strength", 0, 3, 1.2, 0.1),
        ("Glow Radius (pixels)", "bloom_sigma", 1, 30, 12, 1),
        ("Brightness Threshold", "bloom_threshold", 0, 1, 0.55, 0.05)
    ]


class OilPaintingParamsWidget(NumericParamsWidget):

    parameters = [
        ("Painting Intensity", "painting_intensity", 0, 1, 1.0, 0.05),
        ("Color Levels", "color_levels", 3, 24, 10, 1),
        ("Brush Size (% of short side)", "brush_size", 0.2, 4, 1.0, 0.1),
        ("Shadow Saturation", "shadow_saturation", 0, 1, 0.85, 0.05)
    ]


class SportsAuraParamsWidget(NumericParamsWidget):

    parameters = [
        ("Aura Strength", "aura_strength", 0, 2, 1.20, 0.05),
        ("Outline Strength", "outline_strength", 0, 2, 0.85, 0.05),
        ("Glow Radius (% of short side)", "aura_radius", 0.5, 6, 3.0, 0.1),
        ("Background Darkness", "background_darkness", 0, 1, 0.22, 0.05),
        ("Particle Count", "particle_count", 0, 200, 95, 5),
        ("Scanline Strength", "scanline_strength", 0, 1, 0.35, 0.05),
        ("Subject Exposure", "subject_exposure", 0, 1, 0.60, 0.05),
        ("Color Wash", "color_wash", 0, 1, 0.45, 0.05),
        ("Subject Center X", "subject_x", 0, 1, 0.50, 0.05),
        ("Subject Center Y", "subject_y", 0, 1, 0.55, 0.05),
        ("Subject Width", "subject_width", 0.2, 1.5, 0.90, 0.05),
        ("Subject Height", "subject_height", 0.2, 1.5, 1.15, 0.05),
        ("Clothing Sample Position", "clothing_sample", 0.20, 0.95, 0.50, 0.05)
    ]


class NoiseReductionParamsWidget(NumericParamsWidget):

    parameters = [
        ("Noise Reduction Strength", "denoise_strength", 0, 1, 0.90, 0.05),
        ("Filter Radius (pixels)", "denoise_radius", 1, 6, 3, 1),
        ("Detail Preservation", "detail_preservation", 0, 1, 0.65, 0.05),
        ("Noise Sensitivity", "noise_sensitivity", 0.5, 3, 1.0, 0.1)
    ]


class WindowShadowsParamsWidget(NumericParamsWidget):

    parameters = [
        ("Stripe Angle (degrees)", "angle", -180, 180, 65, 5),
        ("Stripe Spacing (relative)", "spacing", 0.04, 0.5, 0.17, 0.01),
        ("Shadow Width (fraction)", "width", 0.1, 0.9, 0.45, 0.05),
        ("Edge Softness", "softness", 0.01, 0.2, 0.05, 0.01),
        ("Shadow Strength", "strength", 0, 1, 0.75, 0.05),
        ("Pattern Shift", "shift", 0, 1, 0.2, 0.05),
        ("Vertical Frame Position", "frame_position", 0, 1, 0.72, 0.01),
        ("Vertical Frame Width (0 = off)", "frame_width", 0, 0.2, 0.06, 0.01),
        ("Sunlight Start (from top)", "light_start", 0, 1, 0.18, 0.01),
        ("Sunlight Transition", "light_transition", 0.01, 0.5, 0.12, 0.01)
    ]

# NUMPY HELPER FUNCTIONS

def smoothstep(x):

    x = np.clip(x, 0, 1)

    return x * x * (3 - 2 * x)


def luminance(img):

    return img @ np.array(
        [0.299, 0.587, 0.114],
        dtype=np.float32
    )


def gaussian_blur(img, sigma):

    radius = max(1, int(np.ceil(3 * sigma)))

    x = np.arange(
        -radius,
        radius + 1,
        dtype=np.float32
    )

    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()

    result = img

    for axis in (0, 1):

        pads = [(0, 0)] * result.ndim
        pads[axis] = (radius, radius)

        padded = np.pad(
            result,
            pads,
            mode="edge"
        )

        result = np.apply_along_axis(
            lambda line: np.convolve(
                line, kernel, mode="valid"
            ),
            axis,
            padded
        )

    return result


def screen(base, light):

    return 1 - (1 - base) * (1 - np.clip(light, 0, 1))


# 1. VOLUMETRIC LIGHTING

def volumetric(img, p):

    h, w = img.shape[:2]

    scale = float(max(h, w))

    sx = p.get("light_x", 0.75) * (w - 1)
    sy = p.get("light_y", 0.05) * (h - 1)

    intensity = p.get("intensity", 1.2)
    density = p.get("density", 0.9)
    decay = p.get("decay", 0.97)
    threshold = p.get("threshold", 0.65)

    if intensity == 0:
        return img.copy()

    x = np.arange(w, dtype=np.float32)[None, :]
    yall = np.arange(h, dtype=np.float32)[:, None]

    bright = np.clip(
        (luminance(img) - threshold)
        / max(1 - threshold, 1e-6),
        0,
        1
    )

    bright *= np.exp(
        -0.5 * (
            ((x - sx) / (0.22 * scale)) ** 2
            + ((yall - sy) / (0.22 * scale)) ** 2
        )
    )

    direction = np.arctan2(
        0.85 * (h - 1) - sy,
        0.45 * (w - 1) - sx
    )

    if (
        abs(0.85 * (h - 1) - sy)
        + abs(0.45 * (w - 1) - sx)
    ) < 1:
        direction = np.pi / 2

    beams = [
        (-0.52, 0.025, 0.45),
        (-0.34, 0.048, 0.82),
        (-0.19, 0.022, 0.62),
        (-0.035, 0.064, 1.0),
        (0.13, 0.031, 0.70),
        (0.29, 0.048, 0.85),
        (0.47, 0.027, 0.50)
    ]

    weights = decay ** np.arange(48, dtype=np.float32)
    weights /= weights.sum()

    color = np.array(
        [1.0, 0.88, 0.65],
        dtype=np.float32
    )

    strength = 1 - np.exp(-1.35 * intensity)
    reach = 0.18 + 0.95 * density

    output = np.empty_like(img)

    rows = max(1, min(h, 262144 // w))

    for start in range(0, h, rows):

        end = min(start + rows, h)

        y = np.arange(
            start, end, dtype=np.float32
        )[:, None]

        dx = (x - sx) / scale
        dy = (y - sy) / scale

        radius = np.sqrt(dx * dx + dy * dy)

        angle = (
            np.arctan2(dy, dx)
            - direction
            + np.pi
        ) % (2 * np.pi) - np.pi

        fan = np.zeros_like(radius)

        for center, sigma, amplitude in beams:

            fan += amplitude * np.exp(
                -0.5 * ((angle - center) / sigma) ** 2
            )

        fade = np.exp(
            -radius / (0.28 + 0.7 * density)
        )

        fade *= smoothstep(
            (reach - radius) / (0.28 * reach)
        )

        fade *= np.exp(
            -radius * (1 - decay) * 6
        )

        scattered = np.zeros_like(radius)

        for i, weight in enumerate(weights, 1):

            t = density * i / len(weights)

            ix = np.clip(
                np.rint(x + (sx - x) * t),
                0,
                w - 1
            ).astype(np.intp)

            iy = np.clip(
                np.rint(y + (sy - y) * t),
                0,
                h - 1
            ).astype(np.intp)

            scattered += bright[iy, ix] * weight

        shafts = (
            np.clip(fan, 0, 1)
            * fade
            * (0.85 + 0.15 * scattered)
        )

        halo = 0.32 * np.exp(
            -0.5 * (radius / 0.065) ** 2
        )

        light = np.clip(
            strength * (shafts + halo),
            0,
            0.82
        )

        output[start:end] = screen(
            img[start:end],
            light[..., None] * color
        )

    return output


# =========================================================
# 2. NEON BLOOM - CYBERPUNK LIGHTING
# =========================================================

def neon_bloom(img, p):

    intensity = np.clip(
        p.get("neon_intensity", 1.0), 0, 1
    )

    strength = np.clip(
        p.get("bloom_strength", 1.2), 0, 3
    )

    sigma = max(1.0, p.get("bloom_sigma", 12))

    threshold = np.clip(
        p.get("bloom_threshold", 0.55), 0, 1
    )

    h, w = img.shape[:2]

    y, x = np.ogrid[:h, :w]

    x = x.astype(np.float32) / max(w - 1, 1)
    y = y.astype(np.float32) / max(h - 1, 1)

    # 1. Extract brightness and preserve local detail
    gray = luminance(img)

    local = gaussian_blur(
        gray, max(1, min(h, w) * 0.007)
    )

    detail = gray - local

    tone = np.clip(
        (gray - 0.035) / 0.965 + 0.65 * detail,
        0, 1
    ) ** 1.2

    # 2. Create directional neon lighting masks
    split = smoothstep((x - 0.46) / 0.23)

    cyan_mask = 1 - split

    pink_mask = split * (
        0.45 + 0.55 * np.exp(
            -((x - 0.72) / 0.20) ** 2
        )
    )

    # 3. Define neon light colors
    cyan = np.array(
        [0.015, 0.52, 1.0],
        dtype=np.float32
    )

    pink = np.array(
        [1.0, 0.012, 0.36],
        dtype=np.float32
    )

    cyan_light = cyan_mask[..., None] * cyan
    pink_light = pink_mask[..., None] * pink

    colored = (
        1.9 * tone[..., None]
        * (cyan_light + pink_light)
    )

    ambient = 0.045 * img

    # 4. Simulate pink rim lighting on local edges
    edge = np.abs(
        np.diff(
            gray,
            axis=1,
            prepend=gray[:, :1]
        )
    )

    rim = smoothstep((edge - 0.025) / 0.18)

    rim_light = (
        0.28
        * rim[..., None]
        * pink_light
        * smoothstep(gray[..., None] / 0.25)
    )

    # 5. Add dark cinematic surroundings
    vignette = 0.45 + 0.55 * np.exp(
        -0.8 * (
            ((x - 0.50) / 0.62) ** 2
            + ((y - 0.43) / 0.75) ** 2
        )
    )

    styled = np.clip(
        (colored + ambient + rim_light)
        * vignette[..., None],
        0, 1
    )

    # 6. Preserve bright existing light sources
    bright = smoothstep(
        (np.max(img, axis=2) - 0.83) / 0.17
    )[..., None]

    styled = (
        styled * (1 - 0.40 * bright)
        + img * (0.40 * bright)
    )

    base = (
        (1 - intensity) * img
        + intensity * styled
    )

    # 7. Selectively apply Gaussian bloom
    peak = np.max(base, axis=2, keepdims=True)

    mask = smoothstep(
        (peak - threshold)
        / max(1 - threshold, 1e-6)
    )

    bloom = gaussian_blur(base * mask, sigma)

    glow = 1 - np.exp(-strength * bloom)

    return np.clip(screen(base, glow), 0, 1)


# =========================================================
# 3. CINEMATIC WINDOW SHADOWS
# =========================================================

def window_shadows(img, p):

    h, w = img.shape[:2]

    y, x = np.ogrid[:h, :w]

    theta = np.deg2rad(
        p.get("angle", 65)
    )

    period = max(
        1,
        p.get("spacing", 0.4) * min(h, w)
    )

    width = p.get("width", 0.34)

    softness = max(
        0.001, p.get("softness", 0.07)
    )

    strength = p.get("strength", 0.65)
    shift = p.get("shift", 0.75)

    # Convert sRGB to linear RGB
    linear = np.where(
        img <= 0.04045,
        img / 12.92,
        ((img + 0.055) / 1.055) ** 2.4
    )

    # Rotate the coordinate system
    u = (
        (x - (w - 1) / 2) * np.cos(theta)
        + (y - (h - 1) / 2) * np.sin(theta)
    )

    # Create periodic window shadows
    phase = (u / period + shift + 0.5) % 1 - 0.5

    shadow = smoothstep(
        (width / 2 + softness - np.abs(phase))
        / (2 * softness)
    )

    # Vertical window frame
    frame_position = np.clip(
        p.get("frame_position", 0.72),
        0,
        1
    )

    frame_width = np.clip(
        p.get("frame_width", 0.06),
        0,
        0.2
    )

    frame_softness = 0.012

    if frame_width > 0:

        x_normalized = x / max(w - 1, 1)

        vertical_shadow = smoothstep(
            (
                frame_width / 2
                + frame_softness
                - np.abs(x_normalized - frame_position)
            ) / (2 * frame_softness)
        )

        shadow = np.maximum(
            shadow,
            vertical_shadow
        )

    shadow = shadow[..., None]

    # Warm sunlight in linear RGB
    sun_gain = 1 + strength * np.array(
        [3.5, 2.4, 1.3],
        dtype=np.float32
    )

    illuminated = (
        linear * sun_gain
        / (1 + linear * (sun_gain - 1))
    )

    shaded = linear * (1 - 0.65 * strength)

    result = (
        illuminated * (1 - shadow)
        + shaded * shadow
    )

    # Keep the upper part of the image unchanged
    light_start = np.clip(
        p.get("light_start", 0.18),
        0,
        1
    )

    light_transition = max(
        0.01,
        p.get("light_transition", 0.12)
    )

    y_normalized = y / max(h - 1, 1)

    illumination_mask = smoothstep(
        (y_normalized - light_start)
        / light_transition
    )[..., None]

    result = linear + (
        result - linear
    ) * illumination_mask

    result = np.clip(result, 0, 1)

    # Convert linear RGB back to sRGB
    result = np.where(
        result <= 0.0031308,
        12.92 * result,
        1.055 * result ** (1 / 2.4) - 0.055
    )

    return np.where(
        illumination_mask == 0,
        img,
        np.clip(result, 0, 1)
    )


# =========================================================
# 4. CHROMATIC OIL PAINTING (NumPy only)
# =========================================================

def kuwahara_filter(img, radius):
    """Edge-preserving smoothing: choose the lowest-variance quadrant."""
    h, w = img.shape[:2]
    r = max(1, int(radius))
    padded = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    output = np.empty_like(img)

    # Integral images allow constant-time rectangular sums.
    # Work in row strips to bound the temporary memory usage.
    rows = max(1, min(h, 300000 // max(w + 2 * r, 1)))
    size = r + 1
    count = float(size * size)

    def integral(a):
        sums = np.cumsum(
            np.cumsum(a, axis=0, dtype=np.float64),
            axis=1, dtype=np.float64
        )
        pads = [(1, 0), (1, 0)] + [(0, 0)] * (a.ndim - 2)
        return np.pad(sums, pads, mode="constant")

    for start in range(0, h, rows):
        end = min(start + rows, h)
        block = padded[start:end + 2 * r]
        nh = end - start

        gray = luminance(block).astype(np.float64)
        sums = integral(gray)
        squares = integral(gray * gray)
        rgb_sums = integral(block)

        def mean(ii, dy, dx):
            y1, y2 = dy, dy + size
            x1, x2 = dx, dx + size
            return (
                ii[y2:y2 + nh, x2:x2 + w]
                - ii[y1:y1 + nh, x2:x2 + w]
                - ii[y2:y2 + nh, x1:x1 + w]
                + ii[y1:y1 + nh, x1:x1 + w]
            ) / count

        best_variance = np.full((nh, w), np.inf)
        best = np.zeros((nh, w, 3), dtype=np.float32)

        # The four overlapping quadrants contain the center pixel.
        for dy, dx in ((0, 0), (0, r), (r, 0), (r, r)):
            mu = mean(sums, dy, dx)
            variance = np.maximum(
                mean(squares, dy, dx) - mu * mu, 0
            )
            rgb_mean = mean(rgb_sums, dy, dx)
            select = variance < best_variance
            best_variance[select] = variance[select]
            best[select] = rgb_mean[select]

        output[start:end] = best

    return output


def chromatic_oil_painting(img, p):
    """Approximate painterly color planes and warm/cool pigments."""
    intensity = np.clip(p.get("painting_intensity", 1.0), 0, 1)
    levels = int(np.clip(round(p.get("color_levels", 10)), 3, 24))
    brush_size = np.clip(p.get("brush_size", 1.0), 0.2, 4)
    shadow_saturation = np.clip(p.get("shadow_saturation", 0.85), 0, 1)

    if intensity == 0:
        return img.copy()

    h, w = img.shape[:2]
    if min(h, w) == 0:
        return img.copy()

    radius = int(np.clip(round(min(h, w) * brush_size / 100), 1, 48))

    # 1. Smooth textures without crossing high-variance boundaries.
    smoothed = kuwahara_filter(img, radius)

    # 2. Short diagonal averaging simulates stroke direction.
    step = max(1, radius // 3)
    padded = np.pad(smoothed, ((step, step), (step, step), (0, 0)), mode="edge")
    direction = (
        0.20 * padded[:h, :w]
        + 0.60 * smoothed
        + 0.20 * padded[2 * step:2 * step + h, 2 * step:2 * step + w]
    )
    gray = luminance(smoothed)
    edge = np.abs(gray - luminance(direction))
    stroke_weight = 0.65 * (1 - smoothstep(edge / 0.10))
    painted = smoothed + stroke_weight[..., None] * (direction - smoothed)

    # 3. Quantize luminance into broad, discrete color planes.
    gray = luminance(painted)
    low, high = np.percentile(gray, [2, 98])
    if high - low > 0.10:
        normalized = np.clip((gray - low) / (high - low), 0, 1)
        tone = 0.65 * normalized + 0.35 * gray
    else:
        tone = gray

    quantized = np.rint(tone * (levels - 1)) / (levels - 1)
    planes = 0.88 * quantized + 0.12 * tone

    # 4. Interpolate through a hand-selected artist's pigment palette.
    # Dark violet -> mauve -> coral -> peach -> warm cream.
    stops = np.array([0.00, 0.17, 0.34, 0.50, 0.67, 0.84, 1.00])
    palette = np.array([
        [0.07, 0.025, 0.12],
        [0.24, 0.09, 0.33],
        [0.46, 0.23, 0.54],
        [0.70, 0.34, 0.50],
        [0.88, 0.50, 0.37],
        [1.00, 0.73, 0.53],
        [1.00, 0.94, 0.82]
    ], dtype=np.float32)

    pigments = np.stack([
        np.interp(planes, stops, palette[:, c])
        for c in range(3)
    ], axis=-1).astype(np.float32)

    original_colors = np.clip(
        painted + (planes - gray)[..., None], 0, 1
    )

    # Prefer chromatic pigment on warm, colorful surfaces while
    # reducing the tint on neutral backgrounds and white objects.
    chroma = np.max(painted, axis=2) - np.min(painted, axis=2)
    warmth = smoothstep((painted[:, :, 0] - painted[:, :, 2] + 0.025) / 0.20)
    color_mask = 0.22 + 0.78 * warmth * smoothstep(chroma / 0.16)

    shadow_mask = 1 - smoothstep((planes - 0.46) / 0.40)
    mix = np.clip(
        color_mask * (0.50 + 0.50 * shadow_saturation * shadow_mask),
        0, 1
    )[..., None]

    result = (1 - mix) * original_colors + mix * pigments

    # 5. Restore selected high-contrast detail (eyes, lips, contours).
    detail = np.clip(luminance(img) - gray, -0.22, 0.22)
    detail_weight = 0.12 + 0.48 * smoothstep((np.abs(detail) - 0.04) / 0.18)
    result = np.clip(result + (detail * detail_weight)[..., None], 0, 1)

    # 6. Blend the painting with the unmodified original.
    return np.clip((1 - intensity) * img + intensity * result, 0, 1)


# =========================================================
# 5. Auramaxxing (NumPy only)
# =========================================================

def aura_subject_mask(img, p):
    """Estimate a soft foreground mask from color statistics and location."""
    h, w = img.shape[:2]

    cx = float(np.clip(p.get("subject_x", 0.50), 0, 1))
    cy = float(np.clip(p.get("subject_y", 0.55), 0, 1))
    sx = float(np.clip(p.get("subject_width", 0.90), 0.2, 1.5)) / 2
    sy = float(np.clip(p.get("subject_height", 1.15), 0.2, 1.5)) / 2

    y, x = np.ogrid[:h, :w]
    x = x.astype(np.float32) / max(w - 1, 1)
    y = y.astype(np.float32) / max(h - 1, 1)

    # A rounded rectangular spatial prior approximately locates a subject.
    distance = np.sqrt(
        ((x - cx) / sx) ** 4 + ((y - cy) / sy) ** 4
    )

    # Center pixels provide foreground color examples.
    # Pixels outside the subject region provide background examples.
    foreground_seed = 1 - smoothstep((distance - 0.25) / 0.40)
    background_seed = smoothstep((distance - 0.90) / 0.45)

    # Sample image borders as additional background evidence.
    border = (
        (x < 0.025) | (x > 0.975)
        | (y < 0.025) | (y > 0.975)
    )
    background_seed = np.maximum(
        background_seed, 0.30 * border * (1 - foreground_seed)
    )

    # Learn two coarse RGB histograms from the automatically chosen seeds.
    bins = 8
    q = np.clip((img * bins).astype(np.int32), 0, bins - 1)
    index = (q[:, :, 0] * bins + q[:, :, 1]) * bins + q[:, :, 2]

    fg = np.bincount(
        index.ravel(), weights=foreground_seed.ravel(),
        minlength=bins ** 3
    ).reshape((bins, bins, bins))

    bg = np.bincount(
        index.ravel(), weights=background_seed.ravel(),
        minlength=bins ** 3
    ).reshape((bins, bins, bins))

    # Smooth nearby color bins, then add a small pseudocount.
    def density(hist):
        result = hist.astype(np.float64)
        for axis in (0, 1, 2):
            pads = [(0, 0)] * 3
            pads[axis] = (1, 1)
            padded = np.pad(result, pads, mode="edge")
            result = (
                0.20 * np.take(padded, range(bins), axis=axis)
                + 0.60 * np.take(padded, range(1, bins + 1), axis=axis)
                + 0.20 * np.take(padded, range(2, bins + 2), axis=axis)
            )
        result = result + 0.5
        return (result / result.sum()).ravel()

    fg_likelihood = density(fg)[index]
    bg_likelihood = density(bg)[index]

    # Combine the log likelihood ratio and a spatial prior.
    color_evidence = np.clip(
        np.log(fg_likelihood / bg_likelihood), -5, 5
    )
    spatial_prior = np.clip(2.4 * (0.95 - distance), -7, 2.4)
    score = 1.15 * color_evidence + spatial_prior

    probability = 1 / (1 + np.exp(-score))
    mask = smoothstep((probability - 0.37) / 0.36)

    # Gradually exclude the space far outside the chosen subject region.
    mask *= 1 - smoothstep((distance - 1.0) / 0.55)

    # For a centered upright portrait, exclude background beside the head.
    # Gradually relax the narrow upper region toward the wider shoulders.
    taper = smoothstep((y - (cy - 0.50 * sy)) / max(0.06, 0.23 * sy))
    head_limit = 0.38 * sx
    near_head = 1 - smoothstep(
        (np.abs(x - cx) - head_limit) / max(0.025, 0.11 * sx)
    )
    mask *= taper + (1 - taper) * near_head

    # Soft edges keep compositing from developing harsh cutout seams.
    return np.clip(
        gaussian_blur(mask.astype(np.float32), max(0.7, min(h, w) * 0.0025)),
        0, 1
    )


def aura_maximum_filter(mask, radius):
    """Separable NumPy dilation used to create a thin exterior contour."""
    r = max(1, int(radius))
    result = mask
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (r, r)
        padded = np.pad(result, pads, mode="edge")
        result = np.lib.stride_tricks.sliding_window_view(
            padded, 2 * r + 1, axis=axis
        ).max(axis=-1)
    return result


def clean_aura_mask(mask, p):
    """Keep the central connected subject and fill small internal holes."""
    h, w = mask.shape
    scale = min(1.0, 192 / max(h, w))
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    ys = np.rint(np.linspace(0, h - 1, sh)).astype(np.intp)
    xs = np.rint(np.linspace(0, w - 1, sw)).astype(np.intp)
    small = mask[np.ix_(ys, xs)]

    # Closing connects small gaps, while removing fragmented interior contours.
    r = max(1, int(round(min(sh, sw) * 0.014)))
    binary = (small >= 0.52).astype(np.float32)
    closed = 1 - aura_maximum_filter(
        1 - aura_maximum_filter(binary, r), r
    )
    binary = closed >= 0.5

    yy, xx = np.ogrid[:sh, :sw]
    cx = float(np.clip(p.get("subject_x", 0.50), 0, 1)) * max(sw - 1, 1)
    cy = float(np.clip(p.get("subject_y", 0.55), 0, 1)) * max(sh - 1, 1)
    weight = 0.15 + 0.85 * np.exp(
        -0.5 * (((xx - cx) / max(1, sw * 0.24)) ** 2
                + ((yy - cy) / max(1, sh * 0.30)) ** 2)
    )

    # Connected components on a small mask (4-connected flood fill).
    def components(binary_image):
        visited = np.zeros_like(binary_image, dtype=bool)
        for sy, sx in np.argwhere(binary_image):
            sy, sx = int(sy), int(sx)
            if visited[sy, sx]:
                continue
            visited[sy, sx] = True
            stack = [(sy, sx)]
            coords = []
            while stack:
                y, x = stack.pop()
                coords.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x),
                               (y, x - 1), (y, x + 1)):
                    if (0 <= ny < sh and 0 <= nx < sw
                            and binary_image[ny, nx] and not visited[ny, nx]):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            yield np.asarray(coords, dtype=np.intp)

    best = None
    best_score = -1
    for component in components(binary):
        yy_c, xx_c = component.T
        score = float(weight[yy_c, xx_c].sum())
        if score > best_score:
            best, best_score = component, score

    # Fall back to the original mask if there is insufficient foreground evidence.
    if best is None or len(best) < max(2, 0.01 * sh * sw):
        return mask

    central = np.zeros((sh, sw), dtype=bool)
    central[best[:, 0], best[:, 1]] = True

    # Fill small holes entirely enclosed by the subject; keep large/open
    # gaps (for example between arms and torso).
    for hole in components(~central):
        hy, hx = hole.T
        touches_border = (
            np.any(hy == 0) or np.any(hy == sh - 1)
            or np.any(hx == 0) or np.any(hx == sw - 1)
        )
        if not touches_border and len(hole) <= 0.045 * sh * sw:
            central[hy, hx] = True

    # Resize the cleaned mask with separable linear interpolation.
    horizontally = np.apply_along_axis(
        lambda row: np.interp(np.linspace(0, sw - 1, w), np.arange(sw), row),
        1, central.astype(np.float32)
    )
    resized = np.apply_along_axis(
        lambda col: np.interp(np.linspace(0, sh - 1, h), np.arange(sh), col),
        0, horizontally
    ).astype(np.float32)

    return np.clip(
        gaussian_blur(resized, max(0.7, min(h, w) * 0.0025)),
        0, 1
    )


def estimate_clothing_color(img, mask, p):
    """Estimate a bright aura color from the dominant torso/clothing hue."""
    h, w = img.shape[:2]

    cx = float(np.clip(p.get("subject_x", 0.50), 0, 1))
    cy = float(np.clip(p.get("subject_y", 0.55), 0, 1))
    width = float(np.clip(p.get("subject_width", 0.90), 0.2, 1.5))
    height = float(np.clip(p.get("subject_height", 1.15), 0.2, 1.5))
    sample = float(np.clip(p.get("clothing_sample", 0.50), 0.20, 0.95))

    # Concentrate on the lower central portion of the subject (torso),
    # rather than faces or the surrounding background.
    torso_y = np.clip(cy + (sample - 0.5) * height, 0, 1)
    y, x = np.ogrid[:h, :w]
    x = x.astype(np.float32) / max(w - 1, 1)
    y = y.astype(np.float32) / max(h - 1, 1)

    torso = np.exp(
        -0.5 * (
            ((x - cx) / max(0.06, 0.16 * width)) ** 2
            + ((y - torso_y) / max(0.05, 0.09 * height)) ** 2
        )
    )
    weight = torso * mask ** 2
    if weight.sum() < 1e-8:
        weight = torso

    # RGB -> hue and saturation using NumPy operations only.
    maximum = np.max(img, axis=2)
    minimum = np.min(img, axis=2)
    delta = maximum - minimum
    safe_delta = np.maximum(delta, 1e-6)
    saturation = delta / np.maximum(maximum, 1e-6)

    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    hue = np.where(
        maximum == r, (g - b) / safe_delta,
        np.where(
            maximum == g, (b - r) / safe_delta + 2,
            (r - g) / safe_delta + 4
        )
    ) / 6
    hue = hue % 1

    # Ignore very dark pixels when estimating hue: their colors are unreliable.
    chromatic = (
        smoothstep((saturation - 0.12) / 0.30)
        * smoothstep((maximum - 0.08) / 0.22)
    )
    color_weight = weight * chromatic

    # Neutral black/white/gray clothing receives a visible silver-white aura.
    if color_weight.sum() < 0.38 * weight.sum():
        return np.array([0.96, 0.96, 0.96], dtype=np.float32)

    # Select the largest weighted circular hue cluster, not a random pixel.
    bins = 24
    hue_index = np.minimum((hue * bins).astype(np.int32), bins - 1)
    hist = np.bincount(
        hue_index.ravel(),
        weights=color_weight.ravel(),
        minlength=bins
    )
    smoothed_hist = (
        hist + 0.45 * np.roll(hist, 1) + 0.45 * np.roll(hist, -1)
    )
    dominant = (int(np.argmax(smoothed_hist)) + 0.5) / bins
    distance = np.abs((hue - dominant + 0.5) % 1 - 0.5)
    cluster = color_weight * (1 - smoothstep((distance - 0.04) / 0.06))

    if cluster.sum() < 1e-8:
        cluster = color_weight

    # Brighten the representative garment color to make it an emissive glow.
    rgb = np.sum(img * cluster[..., None], axis=(0, 1)) / max(
        float(cluster.sum()), 1e-8
    )
    rgb = rgb / max(float(rgb.max()), 1e-6)

    return np.clip(rgb, 0.02, 1).astype(np.float32)


def adaptive_sports_aura(img, p):
    """High-exposure sports poster with adaptive color wash and sparks."""
    if img.size == 0:
        return img.copy()

    strength = float(np.clip(p.get("aura_strength", 1.20), 0, 2))
    outline_strength = float(np.clip(p.get("outline_strength", 0.85), 0, 2))
    radius_pct = float(np.clip(p.get("aura_radius", 3.0), 0.5, 6))
    darkness = float(np.clip(p.get("background_darkness", 0.22), 0, 1))
    particles = int(np.clip(round(p.get("particle_count", 95)), 0, 200))
    lines = float(np.clip(p.get("scanline_strength", 0.35), 0, 1))
    exposure = float(np.clip(p.get("subject_exposure", 0.60), 0, 1))
    wash = float(np.clip(p.get("color_wash", 0.45), 0, 1))

    img = img.astype(np.float32, copy=False)
    h, w = img.shape[:2]
    short = min(h, w)

    # 1. Estimate the subject and discard unrelated disconnected regions.
    raw_mask = aura_subject_mask(img, p)

    # In dark-background portraits, the rectangular spatial prior can
    # incorrectly include almost-black background pixels beside the head.
    # Refine it using the actual image's brightness/contrast before closing.
    peak = np.max(img, axis=2)
    background_values = peak[raw_mask < 0.15]
    if background_values.size >= max(4, int(0.03 * h * w)):
        bg_level = float(np.median(background_values))
        if bg_level < 0.20:
            visible = smoothstep(
                (peak - bg_level - 0.015) / 0.13
            )
            raw_mask = raw_mask * (0.18 + 0.82 * visible)

    mask = clean_aura_mask(raw_mask, p)
    aura_color = estimate_clothing_color(img, mask, p)
    # For colorful clothing, the garment itself supplies reliable aura seeds.
    # This avoids making similar-looking crowd edges into bright contours.
    maximum = np.max(img, axis=2, keepdims=True)
    chromaticity = img / np.maximum(maximum, 1e-6)
    color_distance = np.mean(np.abs(chromaticity - aura_color), axis=2)
    if float(np.max(aura_color) - np.min(aura_color)) > 0.20:
        clothing_match = 1 - smoothstep((color_distance - 0.075) / 0.23)
        clothing_match *= smoothstep((maximum[..., 0] - 0.06) / 0.15)
        garment_mask = clean_aura_mask(mask * clothing_match, p)
        if float(garment_mask.sum()) > 0.035 * h * w:
            # Broaden the garment slightly to retain its actual silhouette.
            glow_mask = 0.83 * garment_mask + 0.17 * mask
        else:
            glow_mask = mask
    else:
        glow_mask = mask

    # A generous feather reduces visible seams if automatic masking is imperfect.
    alpha = gaussian_blur(mask, max(1.0, short * 0.025))[..., None]
    gray = luminance(img)[..., None]

    # 2. Horizontal stadium blur and a brighter monochromatic color wash.
    span = int(np.clip(round(w * 0.020), 1, 40))
    padded = np.pad(img, ((0, 0), (span, span), (0, 0)), mode="edge")
    prefix = np.pad(
        np.cumsum(padded, axis=1, dtype=np.float64),
        ((0, 0), (1, 0), (0, 0)), mode="constant"
    )
    k = 2 * span + 1
    motion = ((prefix[:, k:] - prefix[:, :-k]) / k).astype(np.float32)

    background = 0.52 * img + 0.48 * motion
    background = (
        0.30 * background + 0.70 * luminance(background)[..., None]
    )
    background = np.clip(background ** 0.76, 0, 1)
    background *= 1 - 0.50 * darkness

    # Global color wash reflects the chosen clothing color into the scene.
    background = screen(
        background, wash * (0.24 + 0.42 * luminance(background)[..., None]) * aura_color
    )
    background *= 1 - 0.22 * wash * (1 - aura_color)

    # 3. Subtle scanlines remain in the background only.
    row = np.arange(h, dtype=np.float32)[:, None, None]
    period = max(3.0, h / 160)
    scanlines = 1 - 0.65 * lines * (0.5 + 0.5 * np.cos(2 * np.pi * row / period))
    background *= scanlines

    # 4. Broad, diffused aura instead of a thick, continuous rim.
    glow_sigma = float(np.clip(short * radius_pct / 100, 1.0, 45))
    soft = gaussian_blur(glow_mask, glow_sigma)
    feather = gaussian_blur(glow_mask, max(1.5, glow_sigma * 0.25))
    aura = np.maximum(soft - feather, 0)
    broad = np.maximum(gaussian_blur(glow_mask, glow_sigma * 1.8) - feather, 0)
    glow = np.clip(strength * (0.84 * aura + 0.66 * broad), 0, 0.80)

    # A thin, feathered exterior rim from morphological dilation.
    # The halo is applied AFTER the foreground/background composite.
    # This avoids cutting out the light beside a slightly inaccurate mask.
    contour_radius = max(1, int(round(short * 0.005)))
    silhouette = gaussian_blur(mask, max(0.8, short * 0.0015))
    outer = np.maximum(
        aura_maximum_filter(silhouette, contour_radius) - silhouette, 0
    )
    outline = gaussian_blur(outer, max(0.8, short * 0.0025))

    # Allow soft color spill into dark nearby pixels. This fills false
    # dark block shapes without washing out already-bright skin or clothing.
    dark_pixels = 1 - smoothstep((gray[..., 0] - 0.045) / 0.30)
    backlight = gaussian_blur(mask, max(1.0, glow_sigma * 1.55))
    ambient_spill = (
        0.18 * strength * backlight * dark_pixels
        * (1 - 0.72 * mask)
    )

    # 5. Scattered, softly illuminated graphic fragments outside the subject.
    spark = np.zeros((h, w), dtype=np.float32)
    weights = ((broad + 0.4 * aura) * (1 - glow_mask) ** 2).ravel().astype(np.float64)

    if particles > 0 and strength > 0 and weights.sum() > 1e-8:
        rng = np.random.default_rng(42)
        weights /= weights.sum()
        points = rng.choice(h * w, size=particles, replace=True, p=weights)

        for point in points:
            py, px = divmod(int(point), w)
            r = max(1, int(round(short * rng.uniform(0.004, 0.018))))
            y0, y1 = max(0, py - r), min(h, py + r + 1)
            x0, x1 = max(0, px - r), min(w, px + r + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]

            # Rotated, irregular fragments, not outlines of background objects.
            angle = rng.uniform(-np.pi, np.pi)
            u = (xx - px) * np.cos(angle) + (yy - py) * np.sin(angle)
            v = -(xx - px) * np.sin(angle) + (yy - py) * np.cos(angle)
            shape = np.clip(
                1 - (np.abs(u) + 1.4 * np.abs(v)) / (r + 1), 0, 1
            ) ** 0.50
            spark[y0:y1, x0:x1] = np.maximum(
                spark[y0:y1, x0:x1],
                shape * rng.uniform(0.40, 0.95)
            )

        spark = np.clip(
            strength * (0.65 * spark + 0.40 * gaussian_blur(spark, 1.6)),
            0, 1
        )
        background = screen(background, spark[..., None] * aura_color)

    # 6. Lift subject exposure, sharpen detail and add the same color cast.
    soft_subject = gaussian_blur(img, max(0.8, short * 0.002))
    subject = np.clip(
        img + 0.35 * (img - soft_subject) + 0.15 * (img - gray),
        0, 1
    )
    subject = 1 - (1 - subject) ** (1 + 1.10 * exposure)
    subject = screen(
        subject,
        (0.52 * wash * (0.25 + 0.75 * luminance(subject)[..., None])) * aura_color
    )

    subject *= 1 - 0.18 * wash * (1 - aura_color)

    # Composite first, then add a continuous halo over this result.
    # No hole in the light is created by the foreground alpha.
    combined = np.clip(alpha * subject + (1 - alpha) * background, 0, 1)
    lighting = np.clip(
        (glow + 0.72 * outline_strength * outline)
        * (1 - 0.78 * mask) + ambient_spill,
        0, 0.92
    )
    return np.clip(screen(combined, lighting[..., None] * aura_color), 0, 1)


# =========================================================
# 6. ADAPTIVE NOISE REDUCTION (Noise-aware bilateral filter)
# =========================================================

def estimate_noise_mad(img):
    """Robust Gaussian-noise estimate using adjacent-pixel differences."""
    h, w = img.shape[:2]
    stride = max(1, int(np.sqrt(max(h * w, 1) / 150000)))
    differences = []

    if w > 1:
        a = img[::stride, :-1:stride]
        b = img[::stride, 1::stride]
        differences.append(np.abs(a - b).ravel())

    if h > 1:
        a = img[:-1:stride, ::stride]
        b = img[1::stride, ::stride]
        differences.append(np.abs(a - b).ravel())

    if not differences:
        return 0.0

    # For Gaussian noise, MAD of adjacent differences = 0.67449*sqrt(2)*sigma.
    return float(np.median(np.concatenate(differences)) / (0.67449 * np.sqrt(2)))


def adaptive_noise_reduction(img, p):
    """Spatial and RGB range weighting, adapted to estimated noise."""
    strength = float(np.clip(p.get("denoise_strength", 0.90), 0, 1))
    radius = int(np.clip(round(p.get("denoise_radius", 3)), 1, 6))
    detail = float(np.clip(p.get("detail_preservation", 0.65), 0, 1))
    sensitivity = float(np.clip(p.get("noise_sensitivity", 1.0), 0.5, 3))

    if strength == 0 or img.size == 0:
        return img.copy()

    img = img.astype(np.float32, copy=False)
    h, w = img.shape[:2]
    noise = estimate_noise_mad(img)

    # Images with no measured noise do not require a stronger filter.
    if noise < 0.0005:
        return img.copy()

    spatial_sigma = max(0.8, radius / 1.6)
    range_sigma = float(np.clip(
        noise * sensitivity * (4.0 - 2.0 * detail), 0.008, 0.40
    ))

    # A mildly smoothed guide makes the range weights less sensitive
    # to the very noise that we are trying to remove.
    guide = 0.55 * img + 0.45 * gaussian_blur(img, 0.8)
    pad = ((radius, radius), (radius, radius), (0, 0))
    padded_img = np.pad(img, pad, mode="edge")
    padded_guide = np.pad(guide, pad, mode="edge")
    result = np.empty_like(img)

    # Process row blocks to keep memory bounded.
    rows = max(1, min(h, 200000 // max(w, 1)))

    # Bilateral filter:
    # spatial proximity * color similarity, normalized per pixel.
    for start in range(0, h, rows):
        end = min(start + rows, h)
        center = guide[start:end]
        weighted_sum = np.zeros_like(center)
        weight_sum = np.zeros(center.shape[:2], dtype=np.float32)

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ys = start + radius + dy
                ye = end + radius + dy
                xs = radius + dx
                xe = xs + w

                neighborhood = padded_img[ys:ye, xs:xe]
                nearby_guide = padded_guide[ys:ye, xs:xe]

                spatial_weight = np.exp(
                    -(dx * dx + dy * dy) / (2 * spatial_sigma ** 2)
                )

                difference = nearby_guide - center
                color_distance = np.mean(difference * difference, axis=2)
                range_weight = np.exp(
                    -color_distance / (2 * range_sigma ** 2)
                )

                weight = spatial_weight * range_weight
                weighted_sum += neighborhood * weight[..., None]
                weight_sum += weight

        result[start:end] = weighted_sum / np.maximum(
            weight_sum[..., None], 1e-8
        )

    return np.clip(
        (1 - strength) * img + strength * result, 0, 1
    )


# =========================================================
# CUSTOM OPERATION REGISTRY
# =========================================================

CUSTOM = {
    "Volumetric Lighting": volumetric,
    "Neon Bloom Lighting": neon_bloom,
    "Cinematic Window Shadows": window_shadows,
    "Chromatic Oil Painting": chromatic_oil_painting,
    "Auramaxxing": adaptive_sports_aura,
    "Adaptive Noise Reduction": adaptive_noise_reduction
}


# =========================================================
# CONTROL PANEL
# =========================================================

class tomoghna_mitraControlsWidget(QWidget):

    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):

        super().__init__(parent)

        self.module_manager = module_manager
        self.param_widgets = {}

        self.setup_ui()

    def setup_ui(self):

        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("<h3>Control Panel</h3>"))
        layout.addWidget(QLabel("Operation:"))

        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Gaussian Blur": GaussianParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Power Law (Gamma)": PowerLawParamsWidget,
            "Convolution": ConvolutionParamsWidget,
            "Volumetric Lighting": VolumetricLightParamsWidget,
            "Neon Bloom Lighting": NeonBloomParamsWidget,
            "Cinematic Window Shadows": WindowShadowsParamsWidget,
            "Chromatic Oil Painting": OilPaintingParamsWidget,
            "Auramaxxing": SportsAuraParamsWidget,
            "Adaptive Noise Reduction": NoiseReductionParamsWidget
        }

        for name, cls in operations.items():

            widget = cls()

            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget

            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")

        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(
            self._on_apply_clicked
        )

        self.operation_selector.currentTextChanged.connect(
            self._on_operation_changed
        )

    def _on_apply_clicked(self):

        name = self.operation_selector.currentText()

        params = self.param_widgets[name].get_params()
        params["operation"] = name

        self.process_requested.emit(params)

    def _on_operation_changed(self, name):

        if name in self.param_widgets:

            self.params_stack.setCurrentWidget(
                self.param_widgets[name]
            )


# =========================================================
# MAIN IMAGE MODULE
# =========================================================

class tomoghna_mitraImageModule(IImageModule):

    def __init__(self):

        super().__init__()

        self._controls_widget = None

    def get_name(self):

        return "tomoghna_mitra Module"

    def get_supported_formats(self):

        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(
        self, parent=None, module_manager=None
    ):

        if self._controls_widget is None:

            self._controls_widget = tomoghna_mitraControlsWidget(
                module_manager,
                parent
            )

            self._controls_widget.process_requested.connect(
                self._handle_processing_request
            )

        return self._controls_widget

    def _handle_processing_request(self, params):

        if (
            self._controls_widget
            and self._controls_widget.module_manager
        ):

            self._controls_widget.module_manager.apply_processing_to_current_image(
                params
            )

    def load_image(self, file_path):

        try:

            image_data = imageio.imread(file_path)

            if (
                image_data.ndim == 3
                and image_data.shape[2] in [3, 4]
            ):
                pass

            elif image_data.ndim == 2:

                image_data = image_data[np.newaxis, :]

            else:

                print(
                    f"Warning: Unexpected image dimensions "
                    f"{image_data.shape}"
                )

            return (
                True,
                image_data,
                {"name": file_path.split("/")[-1]},
                None
            )

        except Exception as e:

            print(f"Error loading 2D image {file_path}: {e}")

            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:

        processed_data = image_data.copy()

        operation = params.get("operation")

        # Original Gaussian Blur
        if operation == "Gaussian Blur":

            processed_data = skimage.filters.gaussian(
                processed_data.astype(float),
                sigma=params.get("sigma", 1.0),
                preserve_range=True
            )

        # Original Median Filter
        elif operation == "Median Filter":

            size = params.get("filter_size", 3)

            if size <= 1:
                return processed_data

            footprint = skimage.morphology.disk(
                int(size / 2)
            )

            if (
                processed_data.ndim == 3
                and processed_data.shape[2] in [3, 4]
            ):

                processed_data = np.stack(
                    [
                        skimage.filters.median(
                            processed_data[:, :, i],
                            footprint=footprint
                        )
                        for i in range(processed_data.shape[2])
                    ],
                    axis=-1
                )

            else:

                processed_data = skimage.filters.median(
                    processed_data,
                    footprint=footprint
                )

        # Original Sobel Edge Detection
        elif operation == "Sobel Edge Detect":

            if (
                processed_data.ndim == 3
                and processed_data.shape[2] in [3, 4]
            ):

                gray = rgb2gray(
                    processed_data[:, :, :3]
                )

            else:

                gray = processed_data

            processed_data = skimage.filters.sobel(gray)

        # Original Gamma Correction
        elif operation == "Power Law (Gamma)":

            img = processed_data.astype(float)
            maximum = np.max(img)

            if maximum > 0:

                processed_data = np.power(
                    img / maximum,
                    params.get("gamma", 1.0)
                ) * maximum

        # Original Convolution
        elif operation == "Convolution":

            kernel = params.get("kernel")

            if kernel is not None:

                img = processed_data.astype(float)

                if (
                    img.ndim == 3
                    and img.shape[2] in [3, 4]
                ):

                    processed_data = np.stack(
                        [
                            convolve(
                                img[:, :, i],
                                kernel,
                                mode="reflect"
                            )
                            for i in range(img.shape[2])
                        ],
                        axis=-1
                    )

                else:

                    processed_data = convolve(
                        img,
                        kernel,
                        mode="reflect"
                    )

        # Custom NumPy lighting transformations
        elif operation in CUSTOM:

            if (
                processed_data.ndim != 3
                or processed_data.shape[2] not in [3, 4]
                or processed_data.size == 0
            ):

                return processed_data

            integer = np.issubdtype(
                image_data.dtype,
                np.integer
            )

            maximum = (
                np.iinfo(image_data.dtype).max
                if integer else 1.0
            )

            img = np.clip(
                processed_data[:, :, :3].astype(np.float32)
                / maximum,
                0,
                1
            )

            result = CUSTOM[operation](img, params)

            result = np.clip(result, 0, 1) * maximum

            processed_data[:, :, :3] = (
                np.rint(result) if integer else result
            )

        return processed_data.astype(image_data.dtype)
