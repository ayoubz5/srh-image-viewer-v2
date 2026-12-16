"""ManahilZaheer module: chest X-ray processing plus Cyanotype (NumPy only)."""
import numpy as np
import imageio  # used for image loading only
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
                               QStackedWidget, QDoubleSpinBox, QSpinBox)
from PySide6.QtCore import Signal

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore



# Parameter widgets
class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class NoParamsWidget(BaseParamsWidget):
    """A placeholder widget for operations with no parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}


class SpinParamsWidget(BaseParamsWidget):
    """Builds labelled spin boxes from FIELDS: (key, label, min, max, default, step).
    An int default gives an integer box, a float default gives a decimal box."""
    FIELDS = ()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.boxes = {}
        for key, label, low, high, default, step in self.FIELDS:
            layout.addWidget(QLabel(label))
            box = QSpinBox() if isinstance(default, int) else QDoubleSpinBox()
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(default)
            layout.addWidget(box)
            self.boxes[key] = box
        layout.addStretch()

    def get_params(self) -> dict:
        return {key: box.value() for key, box in self.boxes.items()}


class MultiScaleParamsWidget(SpinParamsWidget):
    FIELDS = (
        ("fine_strength", "Fine detail strength:", 0.0, 3.0, 1.0, 0.1),
        ("medium_strength", "Medium detail strength:", 0.0, 3.0, 0.5, 0.1),
        ("fine_sigma", "Fine scale:", 0.1, 5.0, 1.0, 0.1),
        ("medium_sigma", "Medium scale:", 0.2, 10.0, 3.0, 0.1),
    )


class AdaptiveContrastParamsWidget(SpinParamsWidget):
    FIELDS = (
        ("window_size", "Local window size:", 3, 51, 15, 2),
        ("strength", "Enhancement strength:", 0.0, 2.0, 0.8, 0.1),
        ("noise_floor", "Noise protection:", 0.001, 0.2, 0.02, 0.001),
    )

class CLAHEParamsWidget(SpinParamsWidget):
    FIELDS = (("clip_limit", "Clip limit (x average bin count):", 1.0, 10.0, 2.0, 0.5),
              ("tile_grid", "Tile grid size (N x N):", 1, 32, 8, 1))


class EmbossParamsWidget(SpinParamsWidget):
    FIELDS = (
        ("strength", "Emboss strength:", 0.1, 3.0, 1.0, 0.1),
        ("direction", "Direction:", 0, 3, 0, 1),
    )

    def __init__(self, parent=None):
        super().__init__(parent)

        self.boxes["direction"].setRange(0, 3)


class LungOverlayParamsWidget(SpinParamsWidget):
    FIELDS = (("opacity", "Tint opacity:", 0.0, 1.0, 0.45, 0.05),
              ("sensitivity", "Mask sensitivity:", 0.5, 1.5, 1.0, 0.05))


class UnsharpParamsWidget(SpinParamsWidget):
    FIELDS = (("sigma", "Blur sigma:", 0.1, 10.0, 2.0, 0.5),
              ("amount", "Sharpening amount:", 0.0, 5.0, 1.5, 0.1))


# Cyanotype colours as (shadow, mid-tone, highlight). Edit or add entries here.
CYANOTYPE_PALETTES = {
    "Prussian Blue": ((0, 35, 75), (38, 105, 165), (232, 243, 250)),
    "Bright Blue": ((0, 50, 160), (118, 148, 208), (235, 245, 255)),
    "Faded Print": ((28, 58, 92), (100, 140, 172), (226, 232, 228)),
}


class CyanotypeParamsWidget(SpinParamsWidget):
    FIELDS = (("clip_limit", "Local contrast (CLAHE clip limit):", 1.0, 6.0, 1.5, 0.5),)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.palette_box = QComboBox()
        self.palette_box.addItems(list(CYANOTYPE_PALETTES))
        self.layout().insertWidget(0, QLabel("Palette:"))
        self.layout().insertWidget(1, self.palette_box)

    def get_params(self) -> dict:
        params = super().get_params()
        params["palette"] = self.palette_box.currentText()
        return params



# Image processing (NumPy only).
# All functions expect float images scaled to [0, 1].
# "gray" means a 2D array; "image" means 2D or (H, W, channels).
def convolve2d(channel, kernel, pad_mode="symmetric"):
    kernel = np.asarray(kernel, dtype=float)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")
    h, w = channel.shape
    padded = np.pad(channel, ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad_mode)
    flipped = kernel[::-1, ::-1]  # flipping makes this convolution, not correlation
    out = np.zeros((h, w), dtype=float)
    for i in range(kh):
        for j in range(kw):
            if flipped[i, j] != 0:
                out += flipped[i, j] * padded[i:i + h, j:j + w]
    return out


def emboss(image, strength=1.0, direction=0):
    kernels = [
        np.array([
            [-2, -1, 0],
            [-1,  0, 1],
            [ 0,  1, 2]
        ], dtype=float),

        np.array([
            [ 0, -1, -2],
            [ 1,  0, -1],
            [ 2,  1,  0]
        ], dtype=float),

        np.array([
            [ 0,  1,  2],
            [-1,  0,  1],
            [-2, -1,  0]
        ], dtype=float),

        np.array([
            [ 2,  1,  0],
            [ 1,  0, -1],
            [ 0, -1, -2]
        ], dtype=float)
    ]

    direction = int(np.clip(direction, 0, 3))
    kernel = kernels[direction]

    def apply_emboss(channel):
        response = convolve2d(channel, kernel)

        # Centre the response around mid-grey
        result = 0.5 + strength * response / 4.0

        return np.clip(result, 0, 1)

    return per_channel(image, apply_emboss)


def per_channel(image, func):
    if image.ndim == 2:
        return func(image)
    return np.stack([func(image[..., c]) for c in range(image.shape[2])], axis=-1)


def to_gray(image):
    if image.ndim == 2:
        return image
    return image @ np.array([0.299, 0.587, 0.114])


def on_luminance(image, func):
    if image.ndim == 2:
        return func(image)
    gray = to_gray(image)
    return image + (func(gray) - gray)[..., None]



def clahe(gray, clip_limit=2.0, tile_grid=8):
    if np.ptp(gray) < 1e-8:
        return gray.copy()
    q = np.rint(np.clip(gray, 0, 1) * 255).astype(int)
    h, w = q.shape
    ny = max(1, min(int(tile_grid), h))
    nx = max(1, min(int(tile_grid), w))
    y_edges = np.linspace(0, h, ny + 1).astype(int)
    x_edges = np.linspace(0, w, nx + 1).astype(int)

    # 1) One clipped-histogram lookup table (LUT) per tile
    luts = np.zeros((ny, nx, 256))
    for i in range(ny):
        for j in range(nx):
            tile = q[y_edges[i]:y_edges[i + 1], x_edges[j]:x_edges[j + 1]]
            hist = np.bincount(tile.ravel(), minlength=256).astype(float)
            limit = max(1.0, clip_limit * tile.size / 256)
            excess = np.sum(np.maximum(hist - limit, 0))
            hist = np.minimum(hist, limit) + excess / 256  # redistribute evenly
            luts[i, j] = np.cumsum(hist) / tile.size

    # 2) Bilinear interpolation between the four nearest tile centres
    def neighbours(length, edges):
        centres = (edges[:-1] + edges[1:] - 1) / 2
        position = np.interp(np.arange(length), centres, np.arange(len(centres)))
        low = np.floor(position).astype(int)
        high = np.minimum(low + 1, len(centres) - 1)
        return low, high, position - low

    y0, y1, wy = neighbours(h, y_edges)
    x0, x1, wx = neighbours(w, x_edges)
    y0, y1, wy = y0[:, None], y1[:, None], wy[:, None]  # column vectors to broadcast
    top = (1 - wx) * luts[y0, x0, q] + wx * luts[y0, x1, q]
    bottom = (1 - wx) * luts[y1, x0, q] + wx * luts[y1, x1, q]
    return (1 - wy) * top + wy * bottom


def otsu_threshold(gray):
    gray = np.clip(gray, 0, 1)

    if np.ptp(gray) < 1e-8:
        return np.zeros_like(gray)

    # Convert image to 256 intensity levels
    pixels = np.rint(gray * 255).astype(np.uint8)

    # Calculate histogram
    hist = np.bincount(
        pixels.ravel(),
        minlength=256
    ).astype(float)

    probabilities = hist / pixels.size

    # Cumulative probabilities and means
    omega = np.cumsum(probabilities)
    levels = np.arange(256, dtype=float)
    mu = np.cumsum(probabilities * levels)

    total_mean = mu[-1]

    # Between-class variance
    denominator = omega * (1.0 - omega)

    valid = denominator > 1e-12
    variance = np.zeros(256, dtype=float)

    variance[valid] = (
        (total_mean * omega[valid] - mu[valid]) ** 2
        / denominator[valid]
    )

    threshold = int(np.argmax(variance))

    return (pixels > threshold).astype(float)

def scale_to_unit(response):
    peak = response.max()
    return response / peak if peak > 1e-8 else np.zeros_like(response)


def gaussian_blur(image, sigma=2.0):
    sigma = max(0.1, float(sigma))

    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)

    kernel_1d = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel_1d /= kernel_1d.sum()

    kernel_2d = np.outer(kernel_1d, kernel_1d)

    return per_channel(
        image,
        lambda channel: convolve2d(channel, kernel_2d)
    )

def unsharp_mask(image, sigma, amount):
    return image + amount * (image - gaussian_blur(image, sigma))

def multi_scale_detail_enhancement(
    image,
    fine_strength=1.0,
    medium_strength=0.5,
    fine_sigma=1.0,
    medium_sigma=3.0
):
    fine_sigma = max(0.1, float(fine_sigma))
    medium_sigma = max(fine_sigma + 0.1, float(medium_sigma))

    def enhance(gray):
        # Separate details at two different scales
        fine_blur = gaussian_blur(gray, fine_sigma)
        medium_blur = gaussian_blur(gray, medium_sigma)

        fine_details = gray - fine_blur
        medium_details = fine_blur - medium_blur

        # Add the detail layers back with adjustable strengths
        enhanced = (
            gray
            + fine_strength * fine_details
            + medium_strength * medium_details
        )

        return np.clip(enhanced, 0, 1)

    return on_luminance(image, enhance)

def adaptive_local_contrast(
    image,
    window_size=15,
    strength=0.8,
    noise_floor=0.02
):
    window_size = max(3, int(window_size))
    if window_size % 2 == 0:
        window_size += 1

    strength = max(0.0, float(strength))
    noise_floor = max(1e-6, float(noise_floor))

    # Uniform averaging kernel
    kernel = np.ones(
        (window_size, window_size),
        dtype=float
    ) / (window_size ** 2)

    def enhance(gray):
        local_mean = convolve2d(
            gray, kernel, pad_mode="symmetric"
        )
        # Calculate local variance
        local_square_mean = convolve2d(
            gray ** 2, kernel, pad_mode="symmetric"
        )
        local_variance = np.maximum(
            local_square_mean - local_mean ** 2,
            0
        )
        local_std = np.sqrt(local_variance)
        # Limit enhancement in nearly uniform regions
        denominator = np.maximum(local_std, noise_floor)
        local_detail = (gray - local_mean) / denominator
        enhanced = gray + strength * local_detail * local_std

        return np.clip(enhanced, 0, 1)

    return on_luminance(image, enhance)


def cyanotype(image, palette="Prussian Blue", clip_limit=1.5):
    gray = to_gray(image)
    low, high = np.percentile(gray, (1, 99))  # ignore extreme pixels
    if high - low > 1e-8:
        gray = np.clip((gray - low) / (high - low), 0, 1)
    gray = clahe(gray, clip_limit, 8)
    colours = np.array(CYANOTYPE_PALETTES[palette]) / 255
    return np.stack([np.interp(gray, (0, 0.5, 1), colours[:, c]) for c in range(3)],
                    axis=-1)



def lung_overlay(image, opacity=0.45, sensitivity=1.0):
    gray = to_gray(image)
    smooth = gaussian_blur(gray, 2.0)
    body = smooth > 0.05
    if not body.any():
        return np.stack([gray] * 3, axis=-1)
    values = smooth[body]
    dark = values[otsu_threshold(values[None, :])[0] == 0]
    if dark.size == 0:
        return np.stack([gray] * 3, axis=-1)
    mask = body & (smooth <= dark.max() * sensitivity)

    # Label connected regions; drop those touching the sides or top (outside air)
    h, w = mask.shape
    seen = np.zeros_like(mask)
    regions = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        stack, pixels, outside = [start], [], False
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            outside |= x == 0 or x == w - 1 or y == 0
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if not outside and len(pixels) > 0.01 * h * w:
            regions.append(pixels)

    lungs = np.zeros_like(mask)
    for pixels in sorted(regions, key=len, reverse=True)[:2]:
        lungs[tuple(np.array(pixels).T)] = True

    alpha = (opacity * lungs)[..., None]
    return np.stack([gray] * 3, axis=-1) * (1 - alpha) + np.array([0.0, 0.8, 0.9]) * alpha


# Data type handling
def value_range(data):
    if data.dtype == bool:
        return 0.0, 1.0
    top = float(data.max())
    if np.issubdtype(data.dtype, np.unsignedinteger):
        return 0.0, float(np.iinfo(data.dtype).max)
    if np.issubdtype(data.dtype, np.integer):
        # some loaders store 8/16-bit images in signed 32-bit integers
        if data.min() >= 0:
            for limit in (255, 65535):
                if top <= limit:
                    return 0.0, float(limit)
        info = np.iinfo(data.dtype)
        return float(info.min), float(info.max)
    if top <= 1.0:
        return 0.0, 1.0
    return 0.0, max(255.0, top)


def from_unit(result, low, high, dtype):
    result = np.clip(result, 0, 1)
    if dtype == bool:
        return result > 0.5
    result = result * (high - low) + low
    if np.issubdtype(dtype, np.integer):
        result = np.rint(result)
    return result.astype(dtype)



# Controls and module

class ManahilZaheerControlsWidget(QWidget):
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
            "CLAHE": CLAHEParamsWidget,
            "Unsharp Mask": UnsharpParamsWidget,
            "Cyanotype": CyanotypeParamsWidget,
            "Multi-Scale Detail Enhancement": MultiScaleParamsWidget,
            "Adaptive Local Contrast": AdaptiveContrastParamsWidget,
            "Otsu Thresholding": NoParamsWidget,
            "Emboss": EmbossParamsWidget,
            "Lung Highlight Overlay": LungOverlayParamsWidget,
        }
        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        params = self.param_widgets[operation_name].get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


class ManahilZaheerImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "ManahilZaheer Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = ManahilZaheerControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim not in (2, 3):
                print(f"Warning: Unexpected image dimensions {image_data.shape}")
            metadata = {'name': file_path.split('/')[-1]}
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        data = np.asarray(image_data)
        if data.ndim not in (2, 3) or (data.ndim == 3 and data.shape[2] > 4):
            raise ValueError(f"Unsupported image shape {data.shape}")

        # Separate the alpha channel so no filter treats it as colour
        alpha = None
        colour = data
        if data.ndim == 3 and data.shape[2] in (2, 4):
            colour, alpha = data[..., :-1], data[..., -1:]
        single_channel_3d = colour.ndim == 3 and colour.shape[2] == 1
        if single_channel_3d:
            colour = colour[..., 0]

        # Work on a new float copy in [0, 1]; the original is never modified
        low, high = value_range(colour)
        img = np.nan_to_num((colour.astype(float) - low) / (high - low))
        img = np.clip(img, 0, 1)
        get = params.get

        if operation == "CLAHE":
            out = on_luminance(img, lambda g: clahe(g, get('clip_limit', 2.0),
                                                    get('tile_grid', 8)))
        elif operation == "Unsharp Mask":
            out = unsharp_mask(img, get('sigma', 2.0), get('amount', 1.5))
        elif operation == "Cyanotype":
            # Always three-channel RGB (any alpha channel is dropped)
            rgb = cyanotype(img, get('palette', "Prussian Blue"),
                            get('clip_limit', 1.5))
            return from_unit(rgb, low, high, data.dtype)
        elif operation == "Lung Highlight Overlay":
            rgb = lung_overlay(img, get('opacity', 0.45), get('sensitivity', 1.0))
            return from_unit(rgb, low, high, data.dtype)
        elif operation == "Otsu Thresholding":
            out = otsu_threshold(to_gray(img))

        elif operation == "Emboss":
            out = emboss(img, strength=get("strength", 1.0), direction=get("direction", 0))

        elif operation == "Multi-Scale Detail Enhancement":
            out = multi_scale_detail_enhancement(img, fine_strength=get("fine_strength", 1.0), medium_strength=get("medium_strength", 0.5), fine_sigma=get("fine_sigma", 1.0), medium_sigma=get("medium_sigma", 3.0))

        elif operation == "Adaptive Local Contrast":
            out = adaptive_local_contrast(img, window_size=get("window_size", 15), strength=get("strength", 0.8), noise_floor=get("noise_floor", 0.02))
        else:
            return data.copy()
        
        if operation == "Otsu Thresholding" and data.ndim == 3:
            if data.shape[2] == 4:
                out = np.repeat(out[..., None], 3, axis=-1)
            elif data.shape[2] == 3:
                out = np.repeat(out[..., None], 3, axis=-1)
            elif data.shape[2] == 2:
                out = out[..., None]

        result = from_unit(out, low, high, data.dtype)
        if alpha is not None:
            if result.ndim == 2:  # gray result: repeat as RGB so alpha can be kept
                channels = 3 if data.shape[2] == 4 else 1
                result = np.repeat(result[..., None], channels, axis=-1)
            result = np.concatenate([result, alpha], axis=-1)
        elif single_channel_3d and result.ndim == 2:
            result = result[..., None]
        return result