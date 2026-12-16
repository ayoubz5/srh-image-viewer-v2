import os
import numpy as np
import imageio.v2 as imageio

from numpy.lib.stride_tricks import sliding_window_view

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLabel, QPushButton, QComboBox,
    QStackedWidget, QDoubleSpinBox, QSpinBox
)

from modules.i_image_module import IImageModule

def _as_float_255(image):
    """Convert supported grayscale/RGB/RGBA images to float values in [0,255]."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image; got shape {arr.shape}.")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count in shape {arr.shape}.")

    dtype = arr.dtype
    result = arr.astype(np.float64)

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if info.min < 0:
            result = (result - info.min) * (255.0 / (info.max - info.min))
        elif info.max > 255:
            result *= 255.0 / info.max
    elif np.issubdtype(dtype, np.floating):
        finite = result[np.isfinite(result)]
        if finite.size and finite.min() >= 0 and finite.max() <= 1:
            result *= 255.0

    return np.nan_to_num(result, nan=0.0, posinf=255.0, neginf=0.0), dtype


def _restore_dtype(image, original_dtype):
    """Restore the input dtype and its conventional numeric range."""
    result = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        if info.min < 0:
            result = np.clip(result, 0, 255)
            result = info.min + result * ((info.max - info.min) / 255.0)
        else:
            result = np.clip(result, 0, min(255, info.max))
        return np.rint(result).astype(original_dtype)

    if np.issubdtype(original_dtype, np.floating):
        return (np.clip(result, 0, 255) / 255.0).astype(original_dtype)

    return result.astype(original_dtype)


def _split_alpha(image):
    """Separate an RGBA alpha channel so filters do not alter transparency."""
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _apply_channels(image, function):
    """Apply a 2D function to each grayscale/RGB channel."""
    if image.ndim == 2:
        return function(image)
    return np.stack([function(image[:, :, c]) for c in range(image.shape[2])], axis=2)

def _convolve2d(channel, kernel):
    """Same-size 2D convolution with reflect padding, implemented in NumPy."""
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")
    padded = np.pad(channel, ((kh // 2, kh // 2), (kw // 2, kw // 2)),
                    mode="reflect")
    windows = sliding_window_view(padded, (kh, kw))
    # Flip kernel because this is convolution, not correlation.
    return np.einsum("ijxy,xy->ij", windows, kernel[::-1, ::-1],
                     optimize=True)


def _box_kernel(size):
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    return np.ones((size, size), dtype=np.float64) / (size * size)


def _gaussian_kernel(size, sigma):
    size = max(3, int(size))
    if size % 2 == 0:
        size += 1
    sigma = max(float(sigma), 0.01)
    axis = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def _blur(image, kernel):
    return _apply_channels(image, lambda ch: _convolve2d(ch, kernel))


def _contrast_stretch(image, low_percentile=1.0, high_percentile=99.0):
    def one(ch):
        lo, hi = np.percentile(ch, [low_percentile, high_percentile])
        if hi <= lo:
            return ch.copy()
        return np.clip((ch - lo) * (255.0 / (hi - lo)), 0, 255)
    return _apply_channels(image, one)

def _histogram_equalize(image):
    """Per-channel 256-bin histogram equalization."""
    def one(ch):
        values = np.clip(np.rint(ch), 0, 255).astype(np.uint8)
        hist = np.bincount(values.ravel(), minlength=256)
        cdf = hist.cumsum()
        nonzero = cdf[cdf > 0]
        if nonzero.size == 0:
            return ch.copy()
        cdf_min = nonzero[0]
        denom = cdf[-1] - cdf_min
        if denom <= 0:
            return ch.copy()
        lut = np.clip((cdf - cdf_min) * (255.0 / denom), 0, 255)
        return lut[values]
    return _apply_channels(image, one)


def _gamma_correct(image, gamma=0.7):
    gamma = max(float(gamma), 0.01)
    normalized = np.clip(image, 0, 255) / 255.0
    return 255.0 * np.power(normalized, gamma)


def _sobel(image):
    gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)

    def one(ch):
        gx = _convolve2d(ch, gx_kernel)
        gy = _convolve2d(ch, gy_kernel)
        mag = np.sqrt(gx * gx + gy * gy)
        maximum = mag.max()
        return mag * (255.0 / maximum) if maximum > 0 else mag
    return _apply_channels(image, one)


def _laplacian(image):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
    return _apply_channels(image, lambda ch: _convolve2d(ch, kernel))


def _unsharp_mask(image, sigma=1.2, amount=1.5):
    blurred = _blur(image, _gaussian_kernel(7, sigma))
    return np.clip(image + amount * (image - blurred), 0, 255)

def _fft_spectrum(image):
    """Centered log-magnitude spectrum, normalized for display."""
    def one(ch):
        shifted = np.fft.fftshift(np.fft.fft2(ch))
        magnitude = np.log1p(np.abs(shifted))
        maximum = magnitude.max()
        return magnitude * (255.0 / maximum) if maximum > 0 else magnitude
    return _apply_channels(image, one)


def _frequency_filter(image, cutoff=35.0, filter_type="low", order=2):
    """Butterworth low- or high-pass filter using NumPy's 2D FFT."""
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    distance = np.sqrt((yy - height // 2) ** 2 + (xx - width // 2) ** 2)
    cutoff = max(float(cutoff), 1.0)
    order = max(int(order), 1)
    low_transfer = 1.0 / (1.0 + (distance / cutoff) ** (2 * order))
    transfer = low_transfer if filter_type == "low" else (1.0 - low_transfer)

    def one(ch):
        shifted = np.fft.fftshift(np.fft.fft2(ch))
        restored = np.fft.ifft2(np.fft.ifftshift(shifted * transfer))
        return np.real(restored)
    return _apply_channels(image, one)

def _gray_for_fft(image):
    if image.ndim == 2:
        return image
    rgb = image[:, :, :3]
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


# ---------------------------------------------------------------------------
# Controls belonging only to this student module
# ---------------------------------------------------------------------------

class _ParameterWidget(QWidget):
    def __init__(self, fields, parent=None):
        super().__init__(parent)
        self.controls = {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)

        for key, label, kind, default, minimum, maximum, step in fields:
            if kind == "int":
                control = QSpinBox()
                control.setRange(int(minimum), int(maximum))
                control.setSingleStep(int(step))
                control.setValue(int(default))
            else:
                control = QDoubleSpinBox()
                control.setDecimals(2)
                control.setRange(float(minimum), float(maximum))
                control.setSingleStep(float(step))
                control.setValue(float(default))
            self.controls[key] = control
            form.addRow(label, control)

    def get_params(self):
        return {key: control.value() for key, control in self.controls.items()}

class ImageTechnologiesControls(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager=None, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.parameter_widgets = {}
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Image Technologies</h3>"))
        layout.addWidget(QLabel("Operation:"))

        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.parameter_stack = QStackedWidget()
        layout.addWidget(self.parameter_stack)

        definitions = {
            "Contrast Stretching": [
                ("low_percentile", "Lower percentile:", "float", 1.0, 0.0, 20.0, 0.5),
                ("high_percentile", "Upper percentile:", "float", 99.0, 80.0, 100.0, 0.5),
            ],
            "Histogram Equalization": [],
            "Gamma Correction": [
                ("gamma", "Gamma (below 1 brightens):", "float", 0.7, 0.1, 3.0, 0.1),
            ],
            "Box Filter Denoising": [
                ("kernel_size", "Kernel size (odd):", "int", 3, 1, 15, 2),
            ],
            "Gaussian Denoising": [
                ("kernel_size", "Kernel size (odd):", "int", 5, 3, 21, 2),
                ("sigma", "Gaussian sigma:", "float", 1.2, 0.1, 8.0, 0.1),
            ],
            "Laplacian Sharpening": [
                ("amount", "Sharpening amount:", "float", 0.7, 0.1, 3.0, 0.1),
            ],
            "Unsharp Masking": [
                ("sigma", "Blur sigma:", "float", 1.2, 0.1, 5.0, 0.1),
                ("amount", "Sharpening amount:", "float", 1.5, 0.1, 4.0, 0.1),
            ],
            "Sobel Edge Detection": [],
            "Laplacian Edge Detection": [],
            "FFT Spectrum": [],
            "Butterworth Low-Pass (FFT)": [
                ("cutoff", "Cutoff frequency:", "float", 35.0, 1.0, 300.0, 1.0),
                ("order", "Filter order:", "int", 2, 1, 8, 1),
            ],
            "Butterworth High-Pass (FFT)": [
                ("cutoff", "Cutoff frequency:", "float", 35.0, 1.0, 300.0, 1.0),
                ("order", "Filter order:", "int", 2, 1, 8, 1),
            ],
        }

        for name, fields in definitions.items():
            widget = _ParameterWidget(fields)
            self.parameter_widgets[name] = widget
            self.parameter_stack.addWidget(widget)
            self.operation_selector.addItem(name)

        self.operation_selector.currentIndexChanged.connect(
            self.parameter_stack.setCurrentIndex
        )

        self.apply_button = QPushButton("Apply Processing")
        self.apply_button.clicked.connect(self._apply)
        layout.addWidget(self.apply_button)
        layout.addStretch()

    def _apply(self):
        name = self.operation_selector.currentText()
        params = self.parameter_widgets[name].get_params()
        params["operation"] = name
        self.process_requested.emit(params)

# ---------------------------------------------------------------------------
# Module implementation
# ---------------------------------------------------------------------------

class ImageTechnologiesModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self):
        return "Hadassah's Module"

    def get_supported_formats(self):
        return ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None):
        if self._controls_widget is None:
            self._controls_widget = ImageTechnologiesControls(
                module_manager=module_manager, parent=parent
            )
            self._controls_widget.process_requested.connect(
                self._handle_processing_request
            )
        else:
            self._controls_widget.module_manager = module_manager
        return self._controls_widget

    def _handle_processing_request(self, params):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(
                params
            )

    def load_image(self, file_path):
        try:
            image = imageio.imread(file_path)
            if image.ndim == 3 and image.shape[2] == 4:
                # Preserve RGBA; processing helpers leave alpha untouched.
                pass
            metadata = {
                "name": os.path.basename(file_path),
                "original_shape": tuple(image.shape),
            }
            return True, image, metadata, None
        except Exception as exc:
            print(f"Image Technologies could not load {file_path}: {exc}")
            return False, None, {}, None

    def process_image(self, image_data, metadata, params):
        """
        The ModuleManager in the supplied project calls this with three args:
        process_image(image_data, metadata, params).
        """
        if params is None:
            params = {}

        original = np.asarray(image_data)
        working, original_dtype = _as_float_255(original)
        color, alpha = _split_alpha(working)

        operation = params.get("operation", "Contrast Stretching")

        if operation == "Contrast Stretching":
            result = _contrast_stretch(
                color,
                params.get("low_percentile", 1.0),
                params.get("high_percentile", 99.0),
            )

        elif operation == "Histogram Equalization":
            result = _histogram_equalize(color)

        elif operation == "Gamma Correction":
            result = _gamma_correct(color, params.get("gamma", 0.7))

        elif operation == "Box Filter Denoising":
            result = _blur(color, _box_kernel(params.get("kernel_size", 3)))

        elif operation == "Gaussian Denoising":
            result = _blur(
                color,
                _gaussian_kernel(
                    params.get("kernel_size", 5), params.get("sigma", 1.2)
                ),
            )

        elif operation == "Laplacian Sharpening":
            # Sharpen by subtracting the Laplacian response (negative-center kernel).
            lap = _laplacian(color)
            result = np.clip(
                color - params.get("amount", 0.7) * lap, 0, 255
            )

        elif operation == "Unsharp Masking":
            result = _unsharp_mask(
                color,
                params.get("sigma", 1.2),
                params.get("amount", 1.5),
            )

        elif operation == "Sobel Edge Detection":
            result = _sobel(color)

        elif operation == "Laplacian Edge Detection":
            result = np.abs(_laplacian(color))
            maximum = result.max()
            if maximum > 0:
                result = result * (255.0 / maximum)

        elif operation == "FFT Spectrum":
            # A single-channel spectrum is useful and easier to interpret.
            result = _fft_spectrum(_gray_for_fft(color))

        elif operation == "Butterworth Low-Pass (FFT)":
            result = _frequency_filter(
                color,
                params.get("cutoff", 35.0),
                "low",
                params.get("order", 2),
            )

        elif operation == "Butterworth High-Pass (FFT)":
            result = _frequency_filter(
                color,
                params.get("cutoff", 35.0),
                "high",
                params.get("order", 2),
            )

        else:
            raise ValueError(f"Unknown image-processing operation: {operation}")

        if alpha is not None and result.ndim == 3:
            result = np.concatenate([result, alpha], axis=2)

        return _restore_dtype(result, original_dtype)
