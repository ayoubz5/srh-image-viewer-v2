from pathlib import Path

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton,
                               QComboBox, QDoubleSpinBox, QFileDialog)
from PySide6.QtCore import Signal
import numpy as np
import imageio.v3 as iio  # image loading only; all processing is NumPy

from modules.i_image_module import IImageModule
from modules.eren_oytuner import algorithms as alg

# Optional local folder with dark test photos (not part of the repository).
# If it is missing, the dialog opens in this module's folder instead.
MODULE_DIR = Path(__file__).resolve().parent
DEMO_DIR = MODULE_DIR / "demo_images"


# ==========================================================================
# Operations
# ==========================================================================
# name -> (function(image, params), explanation shown in the GUI, uses gamma?)
# Every function takes a float image in [0, 1] and returns one.
OPERATIONS = {
    "Enhance (Gamma → Stretch)": (
        lambda A, p: alg.enhance(A, p['gamma']),
        "For dark photos.\n"
        "Step 1, gamma: B = A ^ γ  (γ < 1 lifts the dark parts)\n"
        "Step 2, stretch: C = (B − low) / (high − low)\n"
        "  (darkest 0.5 % → black, brightest 0.5 % → white)\n"
        "γ = 1 skips step 1 (stretch only).",
        True),
    "Old Photo (Stretch → Sepia)": (
        lambda A, p: alg.sepia(alg.contrast_stretch(A)),
        "Step 1, stretch: darkest 0.5 % → black, brightest 0.5 % → white.\n"
        "Step 2, sepia: every pixel [R, G, B] is multiplied by a 3 × 3 matrix:\n"
        "  R' = 0.393 R + 0.769 G + 0.189 B\n"
        "  G' = 0.349 R + 0.686 G + 0.168 B\n"
        "  B' = 0.272 R + 0.534 G + 0.131 B\n"
        "Red > green > blue → brown, old-photo look. Needs a colour image.",
        False),
}


# ==========================================================================
# GUI
# ==========================================================================
class ErenOytunerControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Eren Oytuner – Control Panel</h3>"))

        self.demo_button = QPushButton("Open Demo Photo…")
        self.demo_button.setToolTip("Opens the file dialog in this module's demo_images folder")
        layout.addWidget(self.demo_button)

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        self.operation_selector.addItems(list(OPERATIONS))
        layout.addWidget(self.operation_selector)

        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: gray;")
        layout.addWidget(self.info_label)

        self.gamma_label = QLabel("γ (gamma):")
        layout.addWidget(self.gamma_label)
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.1, 3.0)
        self.gamma_spinbox.setSingleStep(0.05)
        self.gamma_spinbox.setValue(0.8)
        layout.addWidget(self.gamma_spinbox)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        layout.addStretch()

        self.demo_button.clicked.connect(self._on_demo_clicked)
        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)
        self._on_operation_changed(self.operation_selector.currentText())

    def _on_demo_clicked(self):
        """Same as the main 'Load Image' button, but starts in demo_images/."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Demo Photo", str(DEMO_DIR if DEMO_DIR.is_dir() else MODULE_DIR),
            "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp);;All Files (*)")
        if file_path and self.module_manager:
            self.module_manager.load_and_process_image(file_path)

    def _on_apply_clicked(self):
        self.process_requested.emit({
            'operation': self.operation_selector.currentText(),
            'gamma': self.gamma_spinbox.value(),
        })

    def _on_operation_changed(self, operation_name: str):
        if operation_name in OPERATIONS:
            _, info, uses_gamma = OPERATIONS[operation_name]
            self.info_label.setText(info)
            self.gamma_label.setVisible(uses_gamma)
            self.gamma_spinbox.setVisible(uses_gamma)


# ==========================================================================
# Module
# ==========================================================================
class ErenOytunerImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Eren Oytuner Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = ErenOytunerControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = iio.imread(file_path)
            if image_data.ndim == 3 and image_data.shape[2] in (1, 2):  # gray (+ alpha)
                image_data = image_data[..., 0]
            if not (image_data.ndim == 2 or
                    (image_data.ndim == 3 and image_data.shape[2] in (3, 4))):
                print(f"Unsupported image shape {image_data.shape}")
                return False, None, {}, None

            metadata = {'name': file_path.replace('\\', '/').split('/')[-1]}
            # Fix the display range to the type's full range (e.g. 0-255).
            # Otherwise the viewer auto-stretches every image to its own
            # min/max, which would hide the effect of brightening.
            if np.issubdtype(image_data.dtype, np.integer):
                metadata['contrast_limits'] = (0, alg.dtype_max(image_data.dtype))
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        if operation not in OPERATIONS:
            print(f"Unknown operation: {operation}")
            return image_data

        func = OPERATIONS[operation][0]
        rgb, alpha = alg.split_alpha(image_data)  # leave transparency untouched
        result = func(alg.to_float(rgb), params)
        return alg.merge_alpha(alg.from_float(result, image_data.dtype), alpha)
