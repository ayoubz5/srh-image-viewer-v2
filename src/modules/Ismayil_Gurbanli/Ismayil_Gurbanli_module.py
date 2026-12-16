from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio # For general image loading (can use Pillow too)
import skimage.filters
import skimage.morphology
from skimage.color import rgb2gray
from scipy.ndimage import convolve

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore

# --- Parameter Widgets for Different Operations ---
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

class GaussianParamsWidget(BaseParamsWidget):
    """A widget for Gaussian blur parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Sigma (Standard Deviation):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setMinimum(0.1)
        self.sigma_spinbox.setMaximum(25.0)
        self.sigma_spinbox.setValue(1.0)
        self.sigma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.sigma_spinbox)
        layout.addStretch()

        



    def get_params(self) -> dict:
        return {'sigma': self.sigma_spinbox.value()}

class PowerLawParamsWidget(BaseParamsWidget):
    """A widget for Power Law (Gamma) Transformation."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Gamma:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setMinimum(0.01)
        self.gamma_spinbox.setMaximum(5.0)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'gamma': self.gamma_spinbox.value()}

class ConvolutionParamsWidget(BaseParamsWidget):
    """A widget for defining a 3x3 convolution kernel."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("3x3 Kernel:"))
        
        grid_layout = QGridLayout()
        self.kernel_inputs = []
        for r in range(3):
            row_inputs = []
            for c in range(3):
                spinbox = QDoubleSpinBox()
                spinbox.setMinimum(-100.0)
                spinbox.setMaximum(100.0)
                spinbox.setValue(0.0)
                # Set center to 1.0 for an identity-like default
                if r == 1 and c == 1:
                    spinbox.setValue(1.0)
                grid_layout.addWidget(spinbox, r, c)
                row_inputs.append(spinbox)
            self.kernel_inputs.append(row_inputs)
        layout.addLayout(grid_layout)

    def get_params(self) -> dict:
        kernel = np.array([[spinbox.value() for spinbox in row] for row in self.kernel_inputs])
        return {'kernel': kernel}

# Define a custom control widget
class BarrelDistortionParamsWidget(BaseParamsWidget):
    """A widget for Barrel/ Fisheye Distortion parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(QLabel("Distortion Coefficient (k)  (0.0 = none, >0 = barrel/fisheye):"))
        self.k_spinbox = QDoubleSpinBox()
        self.k_spinbox.setMinimum(-1.0)
        self.k_spinbox.setMaximum(2.5)
        self.k_spinbox.setSingleStep(0.05)
        self.k_spinbox.setValue(0.35)
        layout.addWidget(self.k_spinbox)

        layout.addWidget(QLabel("Zoom / Scaling Factor (0.5 - 2.5):"))
        self.zoom_spinbox = QDoubleSpinBox()
        self.zoom_spinbox.setMinimum(0.5)
        self.zoom_spinbox.setMaximum(2.5)
        self.zoom_spinbox.setSingleStep(0.05)
        self.zoom_spinbox.setValue(1.0)
        layout.addWidget(self.zoom_spinbox)

        layout.addWidget(QLabel("Center X (0.0 = Left, 0.5 = Center, 1.0 = Right):"))
        self.center_x_spinbox = QDoubleSpinBox()
        self.center_x_spinbox.setMinimum(0.0)
        self.center_x_spinbox.setMaximum(1.0)
        self.center_x_spinbox.setSingleStep(0.05)
        self.center_x_spinbox.setValue(0.5)
        layout.addWidget(self.center_x_spinbox)

        layout.addWidget(QLabel("Center Y (0.0 = Top, 0.5 = Center, 1.0 = Bottom):"))
        self.center_y_spinbox = QDoubleSpinBox()
        self.center_y_spinbox.setMinimum(0.0)
        self.center_y_spinbox.setMaximum(1.0)
        self.center_y_spinbox.setSingleStep(0.05)
        self.center_y_spinbox.setValue(0.5)
        layout.addWidget(self.center_y_spinbox)

        layout.addStretch()



    def get_params(self) -> dict:
        return {'k': self.k_spinbox.value(),
                'zoom': self.zoom_spinbox.value(),
                'center_x': self.center_x_spinbox.value(),
                'center_y': self.center_y_spinbox.value()
                }   

class IsmayilControlsWidget(QWidget):
    # Signal to request processing from the module manager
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

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "Gaussian Blur": GaussianParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Power Law (Gamma)": PowerLawParamsWidget,
            "Convolution": ConvolutionParamsWidget,
            "Barrel/Fisheye Distortion": BarrelDistortionParamsWidget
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
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name # Add operation name to params
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

def apply_barrel_fisheye_distortion(image_data: np.ndarray, k: float, zoom: float = 1.0, center_x: float = 0.5, center_y: float = 0.5) -> np.ndarray:
    """
    Applies radial barrel/fisheye distortion to an image using 100% pure NumPy
    with vectorization and bilinear interpolation.
    
    Formula:
      r_src = r_dst * (1 + k * r_dst^2) / zoom
    """
    h, w = image_data.shape[:2]
    
    # Create destination pixel grid
    y_indices, x_indices = np.mgrid[0:h, 0:w].astype(np.float32)
    
    # Map normalized center coordinates to pixel coordinates
    cx = center_x * w
    cy = center_y * h
    
    # Relative displacement from center
    dx = x_indices - cx
    dy = y_indices - cy
    
    # Distance normalized by the diagonal half-size
    r_max = np.sqrt((w / 2.0) ** 2 + (h / 2.0) ** 2)
    r = np.sqrt(dx**2 + dy**2) / r_max
    
    # Radial distortion model
    distortion_factor = 1.0 + k * (r ** 2)
    
    # Back-project destination coordinates to source coordinates
    src_x = cx + (dx * distortion_factor) / zoom
    src_y = cy + (dy * distortion_factor) / zoom
    
    # Bilinear interpolation grid
    x0 = np.floor(src_x).astype(np.int32)
    x1 = x0 + 1
    y0 = np.floor(src_y).astype(np.int32)
    y1 = y0 + 1
    
    # Interpolation weights
    wx1 = src_x - x0
    wx0 = 1.0 - wx1
    wy1 = src_y - y0
    wy0 = 1.0 - wy1
    
    # Boundary clipping
    x0_clipped = np.clip(x0, 0, w - 1)
    x1_clipped = np.clip(x1, 0, w - 1)
    y0_clipped = np.clip(y0, 0, h - 1)
    y1_clipped = np.clip(y1, 0, h - 1)
    
    # Interpolate channels
    if image_data.ndim == 3:
        wx0_3d = wx0[:, :, np.newaxis]
        wx1_3d = wx1[:, :, np.newaxis]
        wy0_3d = wy0[:, :, np.newaxis]
        wy1_3d = wy1[:, :, np.newaxis]
        
        output = (
            image_data[y0_clipped, x0_clipped] * (wy0_3d * wx0_3d) +
            image_data[y0_clipped, x1_clipped] * (wy0_3d * wx1_3d) +
            image_data[y1_clipped, x0_clipped] * (wy1_3d * wx0_3d) +
            image_data[y1_clipped, x1_clipped] * (wy1_3d * wx1_3d)
        )
    else:
        output = (
            image_data[y0_clipped, x0_clipped] * (wy0 * wx0) +
            image_data[y0_clipped, x1_clipped] * (wy0 * wx1) +
            image_data[y1_clipped, x0_clipped] * (wy1 * wx0) +
            image_data[y1_clipped, x1_clipped] * (wy1 * wx1)
        )
    
    # Mask out-of-bounds source pixels as black
    out_of_bounds = (src_x < 0) | (src_x >= w - 1) | (src_y < 0) | (src_y >= h - 1)
    if out_of_bounds.any():
        output[out_of_bounds] = 0
        
    return output.astype(image_data.dtype)

class IsmayilImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Ismayil Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"] # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = IsmayilControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # Here, the module needs a way to trigger processing in the main app
        # The control widget now has a valid reference to the module manager
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Ensure 2D images are correctly shaped (e.g., handle grayscale vs RGB)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]: # RGB or RGBA
                # napari handles this well, but for processing, sometimes a single channel is needed
                pass
            elif image_data.ndim == 2: # Grayscale
                image_data = image_data[np.newaxis, :] # Add a channel dimension for consistency if desired
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            # Add more metadata: original_shape, file_size, etc.
            return True, image_data, metadata, None # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()

        operation = params.get('operation')

        if operation == "Gaussian Blur":
            sigma = params.get('sigma', 1.0)
            # skimage.filters.gaussian expects float data
            processed_data = skimage.filters.gaussian(processed_data.astype(float), sigma=sigma, preserve_range=True)
        elif operation == "Median Filter":
            filter_size = params.get('filter_size', 3)
            if filter_size <= 1: return processed_data # No change
            # skimage.filters.median
            if processed_data.ndim == 3 and processed_data.shape[2] in [3, 4]: # RGB/RGBA
                # Apply to each channel
                channels = []
                for i in range(processed_data.shape[2]):
                    channels.append(skimage.filters.median(processed_data[:,:,i], footprint=skimage.morphology.disk(int(filter_size/2))))
                processed_data = np.stack(channels, axis=-1)
            else:
                processed_data = skimage.filters.median(processed_data, footprint=skimage.morphology.disk(int(filter_size/2)))
        elif operation == "Sobel Edge Detect":
            # Sobel works on 2D (grayscale) images. Convert if necessary.
            if processed_data.ndim == 3 and processed_data.shape[2] in [3, 4]:
                grayscale_img = rgb2gray(processed_data[:,:,:3])
            else:
                grayscale_img = processed_data
            
            processed_data = skimage.filters.sobel(grayscale_img)
        elif operation == "Power Law (Gamma)":
            gamma = params.get('gamma', 1.0)
            # Normalize to [0, 1]
            input_float = processed_data.astype(float)
            max_val = np.max(input_float)
            if max_val > 0:
                normalized = input_float / max_val
                # Apply gamma correction
                gamma_corrected = np.power(normalized, gamma)
                # Scale back to original range
                processed_data = gamma_corrected * max_val
        elif operation == "Convolution":
            kernel = params.get('kernel')
            if kernel is not None:
                # Convolve works best on float images
                input_float = processed_data.astype(float)
                if input_float.ndim == 3 and input_float.shape[2] in [3, 4]: # RGB/RGBA
                    channels = []
                    for i in range(input_float.shape[2]):
                        channels.append(convolve(input_float[:,:,i], kernel, mode='reflect'))
                    processed_data = np.stack(channels, axis=-1)
                else:
                    processed_data = convolve(input_float, kernel, mode='reflect')

        elif operation == "Barrel/Fisheye Distortion":
            k = params.get('k', 0.35)
            zoom = params.get('zoom', 1.0)
            cx = params.get('center_x', 0.5)
            cy = params.get('center_y', 0.5)
            
            processed_data = apply_barrel_fisheye_distortion(
                processed_data, k=k, zoom=zoom, center_x=cx, center_y=cy
            )
        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data