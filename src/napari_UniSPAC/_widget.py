import csv
from pathlib import Path
from datetime import datetime
from napari.utils.notifications import show_info, show_warning
from qtpy.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QWidget,
    QLabel,
    QComboBox,
    QRadioButton,
    QGroupBox,
    QScrollArea,
    QLineEdit,
    QCheckBox,
    QFileDialog,
    QSlider,
    QApplication,
    QProgressDialog,
    QListWidget,
    QFrame,
    QSizePolicy,
)
from qtpy.QtGui import QIntValidator, QDoubleValidator
from qtpy import QtCore
from qtpy.QtCore import Qt
import napari
import numpy as np
from enum import Enum
from collections import deque, defaultdict
from contextlib import contextmanager, nullcontext
import inspect
import threading
import time
from napari_UniSPAC.checkpoints import (
    get_cached_widget_model_types,
    get_widget_2d_checkpoint_path,
    get_widget_3d_checkpoint_path,
)
from napari_UniSPAC.segNeuro import segEM2d, segEM_3d_trace
from napari_UniSPAC.affinity_waterz_seg import (
    segmentation_from_predicted_affinity,
    segmentation_from_predicted_affinity_volume,
)
from scipy.ndimage import binary_dilation, distance_transform_edt
# from napari_UniSPAC.utils import normalize
import torch
from vispy.util.keys import SHIFT
import copy
import warnings
from superqt.utils import qdebounced
from napari_UniSPAC.slicer import slicer
from napari_UniSPAC.online_learning import (
    save_online_mask_head_checkpoint,
    slugify_filename_component,
    train_mask_head_online,
)
from skimage.measure import label as label_cca

class AnnotatorMode(Enum):
    NONE = 0
    CLICK = 1
    BBOX = 2
    AUTO = 3


class SegmentationMode(Enum):
    SEMANTIC = 0
    INSTANCE = 1


class BboxState(Enum):
    CLICK = 0
    DRAG = 1
    RELEASE = 2

UniSPAC_MODELS = {
    "UniSPAC (human test)": {"model": 0},
}

MAX_UNDO_STEPS = 10

_CHECKPOINT_SUFFIXES = frozenset({".model", ".ckpt", ".pth", ".pt"})

ONLINE_LEARN_MIN_NEURONS = 4



class UniSPACwidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.selected_checkpoint_paths = {"weights_2d": None, "weights_3d": None}
        self.checkpoint_search_dirs = []
        self.available_2d_checkpoint_paths = []
        self._checkpoint_scan_root = None

        self.annotator_mode = AnnotatorMode.NONE
        self.segmentation_mode = SegmentationMode.SEMANTIC

        if not torch.cuda.is_available():
            if not torch.backends.mps.is_available():
                self.device = "cpu"
            else:
                self.device = "mps"
        else:
            self.device = "cuda"

        main_layout = QVBoxLayout()

        # self.scroll_area = QScrollArea()
        # self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        # self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        # self.scroll_area.setWidgetResizable(True)

        self.layer_types = {"image": napari.layers.image.image.Image, "labels": napari.layers.labels.labels.Labels}

        l_model_type = QLabel("Select model type:")
        main_layout.addWidget(l_model_type)

        self.cb_model_type = QComboBox()
        main_layout.addWidget(self.cb_model_type)

        load_model_row = QHBoxLayout()
        self.btn_load_model_folder = QPushButton("Load from folder")
        self.btn_load_model_folder.setToolTip(
            "Choose a folder; UniSPAC loads the selected segEM2d checkpoint plus the first matching segEM3d file."
        )
        self.btn_load_model_folder.clicked.connect(self._load_model_from_folder)
        load_model_row.addWidget(self.btn_load_model_folder)
        self.cb_checkpoint_2d = QComboBox()
        self.cb_checkpoint_2d.setEnabled(False)
        self.cb_checkpoint_2d.setToolTip(
            "After Load from folder, pick a segEM2d checkpoint; if it differs from the current 2D model, it loads automatically. 3D is unchanged."
        )
        self.cb_checkpoint_2d.currentIndexChanged.connect(self._on_selected_2d_checkpoint_changed)
        load_model_row.addWidget(self.cb_checkpoint_2d)
        main_layout.addLayout(load_model_row)
        self.label_model_status_2d = QLabel()
        self.label_model_status_2d.setWordWrap(True)
        main_layout.addWidget(self.label_model_status_2d)
        self.label_model_status_3d = QLabel()
        self.label_model_status_3d.setWordWrap(True)
        main_layout.addWidget(self.label_model_status_3d)
        self.loaded_model = None
        self.is_2d_model_loaded = False
        self.is_3d_model_loaded = False
        self.model_load_status = {
            "2d": {"loaded": False, "filename": None, "message": "Not loaded"},
            "3d": {"loaded": False, "filename": None, "message": "Not loaded"},
        }
        self._shift_trace_active = False
        self.init_model_type_combobox()
        self._refresh_model_status_labels()


        l_image_layer = QLabel("Select input image layer:")
        main_layout.addWidget(l_image_layer)

        self.cb_image_layers = QComboBox()
        self.cb_image_layers.addItems(self.get_layer_names("image"))
        self.cb_image_layers.currentTextChanged.connect(self.on_image_change)
        self.cb_image_layers.currentTextChanged.connect(self._check_activate_btn)
        main_layout.addWidget(self.cb_image_layers)

        l_label_layer = QLabel("Select output labels layer:")
        main_layout.addWidget(l_label_layer)

        self.cb_label_layers = QComboBox()
        self.cb_label_layers.addItems(self.get_layer_names("labels"))
        self.cb_label_layers.currentTextChanged.connect(self._check_activate_btn)
        main_layout.addWidget(self.cb_label_layers)

        self.comboboxes = [{"combobox": self.cb_image_layers, "layer_type": "image"}, {"combobox": self.cb_label_layers, "layer_type": "labels"}]

        self.g_annotation = QGroupBox("Annotation mode")
        self.l_annotation = QVBoxLayout()

        self.rb_click = QRadioButton("Click")
        self.rb_click.setChecked(True)
        self.rb_click.setToolTip("Positive Click: Left Mouse Button\n \n"
                                 "Negative Click: Right Mouse Button\n \n"
                                 "Pick Label: Middle Mouse Button\n \n"
                                 "Trace Click (+z): Shift + Left Mouse Button\n"
                                 "Trace Click (-z): Shift + Right Mouse Button\n \n"
                                 "Increment Label: M\n \n")
        self.l_annotation.addWidget(self.rb_click)
        self.rb_click.clicked.connect(self.on_everything_mode_checked)

        # self.rb_bbox = QRadioButton("Bounding Box (WIP)")
        # self.rb_bbox.setEnabled(False)
        # self.rb_bbox.setToolTip("This mode is still Work In Progress (WIP)")
        # self.rb_bbox.setStyleSheet("color: gray")
        # self.l_annotation.addWidget(self.rb_bbox)

        self.rb_auto = QRadioButton("Everything")
        # self.rb_auto.setEnabled(False)
        # self.rb_auto.setStyleSheet("color: gray")
        self.rb_auto.setToolTip("Creates automatically an instance segmentation \n"
                                            "of the entire image.\n"
                                            "No user interaction possible.")
        self.l_annotation.addWidget(self.rb_auto)
        self.rb_auto.clicked.connect(self.on_everything_mode_checked)

        self.g_annotation.setLayout(self.l_annotation)
        main_layout.addWidget(self.g_annotation)

        self.g_segmentation = QGroupBox("Segmentation mode")
        self.l_segmentation = QVBoxLayout()

        self.rb_semantic = QRadioButton("Semantic")
        self.rb_semantic.setChecked(True)
        self.rb_semantic.setToolTip("Enables the user to create a \n"
                                 "multi-label (semantic) segmentation of different classes.\n \n"
                                 "All objects from the same class \n"
                                 "should be given the same label by the user.\n \n"
                                 "The current label can be changed by the user \n"
                                 "on the labels layer pane after selecting the labels layer.")
        # self.rb_semantic.setEnabled(False)
        # self.rb_semantic.setStyleSheet("color: gray")
        # self.l_segmentation.addWidget(self.rb_semantic)

        self.rb_instance = QRadioButton("Instance")
        self.rb_instance.setToolTip("Enables the user to create an \n"
                                 "instance segmentation of different objects.\n \n"
                                 "Objects can be from the same or different classes,\n"
                                 "but each object should be given a unique label by the user. \n \n"
                                 "The current label can be changed by the user \n"
                                 "on the labels layer pane after selecting the labels layer.")
        # self.rb_instance.setEnabled(False)
        # self.rb_instance.setStyleSheet("color: gray")
        # self.l_segmentation.addWidget(self.rb_instance)

        self.rb_semantic.clicked.connect(self.on_segmentation_mode_changed)
        self.rb_instance.clicked.connect(self.on_segmentation_mode_changed)

        self.g_segmentation.setLayout(self.l_segmentation)
        # main_layout.addWidget(self.g_segmentation)

        ###########################Trace chooses##################################
        trace_slices_type = QLabel("Select tracing slices:")
        main_layout.addWidget(trace_slices_type)
        self.trace_slices = 8

        self.trace_slices_type = QComboBox()
        main_layout.addWidget(self.trace_slices_type)

        self.init_trace_slices_type_combobox()
        ###########################Trace chooses##################################

        self.btn_activate = QPushButton("Activate")
        self.btn_activate.clicked.connect(self._activate)
        self.btn_activate.setEnabled(False)
        self.is_active = False
        self._label_mode_before_activate = None
        main_layout.addWidget(self.btn_activate)

        self.btn_undo = QPushButton("Undo last step")
        self.btn_undo.clicked.connect(self._undo_last_action)
        self.btn_undo.setEnabled(False)
        main_layout.addWidget(self.btn_undo)

        self.btn_clear_slice_prompts = QPushButton("Clear current slice prompts")
        self.btn_clear_slice_prompts.clicked.connect(self._clear_current_slice_prompts)
        self.btn_clear_slice_prompts.setEnabled(False)
        main_layout.addWidget(self.btn_clear_slice_prompts)

        self.g_online = QGroupBox("Online learning (2D mask head)")
        self.l_online = QVBoxLayout()
        self.list_online_neurons = QListWidget()
        self.list_online_neurons.setMaximumHeight(160)
        self.list_online_neurons.setToolTip(
            "Neurons recorded for online fine-tuning. "
            "Switching the paint/selected label (e.g. M or the labels UI) auto-adds the previous label "
            "when it has mask pixels; you can also use “Add current neuron”."
        )
        self.l_online.addWidget(self.list_online_neurons)
        row_online = QHBoxLayout()
        self.btn_online_add_current = QPushButton("Add current neuron")
        self.btn_online_add_current.setToolTip(
            "Record the selected label mask. Online learning will synthesize one-click prompts."
        )
        self.btn_online_add_current.clicked.connect(self._on_online_add_current_neuron)
        row_online.addWidget(self.btn_online_add_current)
        self.btn_online_clear_list = QPushButton("Clear list")
        self.btn_online_clear_list.clicked.connect(self._on_online_clear_recorded_neurons)
        row_online.addWidget(self.btn_online_clear_list)
        self.l_online.addLayout(row_online)
        self.btn_online_learn = QPushButton(
            "Online learning (need ≥{} neurons)".format(ONLINE_LEARN_MIN_NEURONS)
        )
        self.btn_online_learn.setEnabled(False)
        self.btn_online_learn.setToolTip(
            "Fine-tune the loaded segEM2d mask head on recorded neurons (AGEM-style gradient projection). "
            "Saves a new checkpoint under the loaded 2D checkpoint directory."
        )
        self.btn_online_learn.clicked.connect(self._on_online_learn_clicked)
        self.l_online.addWidget(self.btn_online_learn)
        self.g_online.setLayout(self.l_online)
        main_layout.addWidget(self.g_online)

        self.btn_mode_switch = QPushButton("Switch to BBox Mode")
        self.btn_mode_switch.clicked.connect(self._switch_mode)
        self.btn_mode_switch.setEnabled(False)
        # main_layout.addWidget(self.btn_mode_switch)

        self.check_prev_mask = QCheckBox('Use previous UniSPAC prediction (recommended)')
        self.check_prev_mask.setEnabled(False)
        self.check_prev_mask.setChecked(True)
        main_layout.addWidget(self.check_prev_mask)

        self.check_save_click_history = QCheckBox("Save click history")
        self.check_save_click_history.setChecked(False)
        self.check_save_click_history.setToolTip(
            "Append effective interactions to click_history【YYYY-MM-DD】.csv (columns include "
            "interaction_category: canvas_prompt / canvas_trace / canvas_pick_label / button / hotkey, "
            "and action_type). Written under the process working directory."
        )
        row_click_history = QHBoxLayout()
        row_click_history.addStretch(1)
        row_click_history.addWidget(self.check_save_click_history)
        main_layout.addLayout(row_click_history)

        self.check_auto_inc_bbox= QCheckBox('Auto increment bounding box label')
        self.check_auto_inc_bbox.setEnabled(False)
        self.check_auto_inc_bbox.setChecked(True)
        # main_layout.addWidget(self.check_auto_inc_bbox)

        container_widget_info = QWidget()
        container_layout_info = QVBoxLayout(container_widget_info)
        container_layout_info.setContentsMargins(0, 0, 0, 0)
        container_layout_info.setSpacing(2)

        self.g_size = QGroupBox("Point Settings")
        self.l_size = QVBoxLayout()

        l_point_size = QLabel("Point Size:")
        self.l_size.addWidget(l_point_size)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_point_size = QLineEdit()
        self.le_point_size.setText("1")
        self.le_point_size.setValidator(validator)
        self.l_size.addWidget(self.le_point_size)

        l_bbox_edge_width = QLabel("Bounding Box Edge Width:")
        self.l_size.addWidget(l_bbox_edge_width)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_bbox_edge_width = QLineEdit()
        self.le_bbox_edge_width.setText("1")
        self.le_bbox_edge_width.setValidator(validator)
        self.l_size.addWidget(self.le_bbox_edge_width)
        self.g_size.setLayout(self.l_size)
        # container_layout_info.addWidget(self.g_size)

        self.g_info_compact = QGroupBox("Info & shortcuts")
        self.g_info_compact.setStyleSheet(
            "QGroupBox { margin-top: 0.35em; padding-top: 0; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 6px; padding: 0 3px; }"
        )
        l_info_compact = QVBoxLayout()
        l_info_compact.setSpacing(3)
        l_info_compact.setContentsMargins(4, 2, 4, 2)

        self.label_info_tooltip = QLabel(
            "Human-test model: leave-human-out checkpoints. "
            "UniSPAC: unified segmentation for proofreading & connectomics."
        )
        self.label_info_tooltip.setWordWrap(True)
        l_info_compact.addWidget(self.label_info_tooltip)

        grid_shortcuts = QGridLayout()
        grid_shortcuts.setHorizontalSpacing(8)
        grid_shortcuts.setVerticalSpacing(1)
        shortcut_rows = [
            ("Positive click", "Left mouse button"),
            ("Negative click", "Right mouse button"),
            ("Pick label", "Middle mouse button"),
            ("Trace click (+z slice)", "Shift + left mouse button"),
            ("Trace click (−z slice)", "Shift + right mouse button"),
            ("Increment label", "M key"),
        ]
        for r, (action, control) in enumerate(shortcut_rows):
            la = QLabel(action)
            lb = QLabel(control)
            la.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            lb.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            lb.setWordWrap(True)
            grid_shortcuts.addWidget(la, r, 0)
            grid_shortcuts.addWidget(lb, r, 1)
        grid_shortcuts.setColumnStretch(1, 1)
        l_info_compact.addLayout(grid_shortcuts)

        self.label_trace_status = QLabel("Shift released: normal 2D interaction mode.")
        self.label_trace_status.setWordWrap(True)
        self.label_trace_status.setMaximumWidth(268)
        self.label_trace_status.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.label_trace_status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        l_info_compact.addWidget(self.label_trace_status, 0, Qt.AlignLeft)

        self.g_info_compact.setLayout(l_info_compact)
        container_layout_info.addWidget(self.g_info_compact)

        scroll_area_info = QScrollArea()
        scroll_area_info.setWidgetResizable(True)
        scroll_area_info.setWidget(container_widget_info)
        scroll_area_info.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area_info.setFrameShape(QFrame.NoFrame)
        main_layout.addWidget(scroll_area_info)

        self.scroll_area_auto = self.init_auto_mode_settings()
        main_layout.addWidget(self.scroll_area_auto)

        self.setLayout(main_layout)

        self.image_name = None
        self.image_layer = None
        self.label_layer = None
        self.label_layer_changes = None
        self.label_color_mapping = None
        self.points_layer = None
        self.points_layer_name = "Ignore this layer1"  # "Ignore this layer <hidden>"
        self.old_points = np.zeros(0)
        self.point_size = 10
        self.le_point_size.setText(str(self.point_size))
        self.bbox_layer = None
        self.bbox_layer_name = "Ignore this layer2"
        self.bbox_edge_width = 10
        self.le_bbox_edge_width.setText(str(self.bbox_edge_width))

        self.UniSPAC2D_model = None
        self.UniSPAC3D_model = None
        self.sam_predictor = None
        self.sam_logits = None
        self.raw_tensors = None

        self._everything_aff_crop = None
        self._everything_aff_z = None
        self._everything_aff_volume = None
        self._undo_history = deque(maxlen=MAX_UNDO_STEPS)
        self._redo_history = deque(maxlen=MAX_UNDO_STEPS)
        self._label_paint_undo_connected = False
        self._label_paint_hook_layer = None
        self._label_paint_hook_layers = {}
        self._label_data_undo_cache = {}
        self._label_data_hook_layers = {}
        self._suppress_widget_label_undo_hooks = False
        self._interactive_teacher_cache = None
        self._interactive_teacher_z = None

        self.points = defaultdict(list)
        self.point_label = None

        self.bboxes = defaultdict(list)

        self._online_learning_records = []
        self._online_learning_recorded_label_ids = set()
        self._online_learning_prev_selected_label = None
        self._online_learning_sel_label_connected = False

        self.init_comboboxes()
        self._update_trace_status_indicator(False)
        QApplication.instance().installEventFilter(self)
        self._register_middle_pick_label_callback()
        # Default ≥ padded 1024² (~1056) so common EM tiles run as one forward pass (faster than 2×2 tiling).
        # Lower this if GPU runs out of memory on large slices.
        self.inference_tile_size_2d = 1280
        self.inference_tile_overlap_2d = 128
        self.inference_tile_size_3d = 192
        self.inference_tile_overlap_3d = 48
        self.inference_tile_depth_3d = 64
        self.inference_tile_depth_overlap_3d = 16

        self._update_online_learning_button_state()

        # self.viewer.window.qt_viewer.layers.model().filterAcceptsRow = self._myfilter


        


    def init_auto_mode_settings(self):
        container_widget_auto = QWidget()
        container_layout_auto = QVBoxLayout(container_widget_auto)

        self._init_affinity_waterz_panel(container_layout_auto)

        self.g_auto_mode_settings = QGroupBox("Everything Mode Settings (legacy, unused)")
        self.l_auto_mode_settings = QVBoxLayout()

        l_points_per_side = QLabel("Points per side:")
        self.l_auto_mode_settings.addWidget(l_points_per_side)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_points_per_side = QLineEdit()
        self.le_points_per_side.setText("32")
        self.le_points_per_side.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_points_per_side)

        l_points_per_batch = QLabel("Points per batch:")
        self.l_auto_mode_settings.addWidget(l_points_per_batch)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_points_per_batch = QLineEdit()
        self.le_points_per_batch.setText("64")
        self.le_points_per_batch.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_points_per_batch)

        l_pred_iou_thresh = QLabel("Prediction IoU threshold:")
        self.l_auto_mode_settings.addWidget(l_pred_iou_thresh)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_pred_iou_thresh = QLineEdit()
        self.le_pred_iou_thresh.setText("0.88")
        self.le_pred_iou_thresh.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_pred_iou_thresh)

        l_stability_score_thresh = QLabel("Stability score threshold:")
        self.l_auto_mode_settings.addWidget(l_stability_score_thresh)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_stability_score_thresh = QLineEdit()
        self.le_stability_score_thresh.setText("0.95")
        self.le_stability_score_thresh.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_stability_score_thresh)

        l_stability_score_offset = QLabel("Stability score offset:")
        self.l_auto_mode_settings.addWidget(l_stability_score_offset)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_stability_score_offset = QLineEdit()
        self.le_stability_score_offset.setText("1.0")
        self.le_stability_score_offset.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_stability_score_offset)

        l_box_nms_thresh = QLabel("Box NMS threshold:")
        self.l_auto_mode_settings.addWidget(l_box_nms_thresh)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_box_nms_thresh = QLineEdit()
        self.le_box_nms_thresh.setText("0.7")
        self.le_box_nms_thresh.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_box_nms_thresh)

        l_crop_n_layers = QLabel("Crop N layers")
        self.l_auto_mode_settings.addWidget(l_crop_n_layers)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_crop_n_layers = QLineEdit()
        self.le_crop_n_layers.setText("0")
        self.le_crop_n_layers.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_crop_n_layers)

        l_crop_nms_thresh = QLabel("Crop NMS threshold:")
        self.l_auto_mode_settings.addWidget(l_crop_nms_thresh)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_crop_nms_thresh = QLineEdit()
        self.le_crop_nms_thresh.setText("0.7")
        self.le_crop_nms_thresh.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_crop_nms_thresh)

        l_crop_overlap_ratio = QLabel("Crop overlap ratio:")
        self.l_auto_mode_settings.addWidget(l_crop_overlap_ratio)
        validator = QDoubleValidator()
        validator.setRange(0.0, 1.0)
        validator.setDecimals(5)
        self.le_crop_overlap_ratio = QLineEdit()
        self.le_crop_overlap_ratio.setText("0.3413")
        self.le_crop_overlap_ratio.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_crop_overlap_ratio)

        l_crop_n_points_downscale_factor = QLabel("Crop N points downscale factor")
        self.l_auto_mode_settings.addWidget(l_crop_n_points_downscale_factor)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_crop_n_points_downscale_factor = QLineEdit()
        self.le_crop_n_points_downscale_factor.setText("1")
        self.le_crop_n_points_downscale_factor.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_crop_n_points_downscale_factor)

        l_min_mask_region_area = QLabel("Min mask region area")
        self.l_auto_mode_settings.addWidget(l_min_mask_region_area)
        validator = QIntValidator()
        validator.setRange(0, 9999)
        self.le_min_mask_region_area = QLineEdit()
        self.le_min_mask_region_area.setText("0")
        self.le_min_mask_region_area.setValidator(validator)
        self.l_auto_mode_settings.addWidget(self.le_min_mask_region_area)

        # self.g_auto_mode_settings.setContentLayout(self.l_auto_mode_settings)
        self.g_auto_mode_settings.setLayout(self.l_auto_mode_settings)
        self.g_auto_mode_settings.setVisible(False)
        # main_layout.addWidget(self.g_auto_mode_settings)
        container_layout_auto.addWidget(self.g_auto_mode_settings)

        scroll_area_auto = QScrollArea()
        scroll_area_auto.setWidgetResizable(True)
        scroll_area_auto.setWidget(container_widget_auto)
        scroll_area_auto.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area_auto.setMinimumHeight(200)
        scroll_area_auto.hide()

        return scroll_area_auto

    def _init_affinity_waterz_panel(self, container_layout_auto):
        self.g_affinity_waterz = QGroupBox("Everything: affinity → watershed → waterz")
        self.l_affinity_waterz = QVBoxLayout()

        tip = QLabel(
            "Higher merge threshold → more merging (less oversegmentation). "
            "Larger seed spacing → fewer watershed seeds (coarser initial fragments)."
        )
        tip.setWordWrap(True)
        self.l_affinity_waterz.addWidget(tip)

        self.l_affinity_waterz.addWidget(QLabel("Waterz merge threshold"))
        row_w = QHBoxLayout()
        self.slider_waterz_threshold = QSlider(Qt.Horizontal)
        self.slider_waterz_threshold.setRange(30, 99)
        self.slider_waterz_threshold.setValue(85)
        self.slider_waterz_threshold.setToolTip(
            "Higher values merge more neighboring fragments (reduce oversegmentation). "
            "Lower if instances are incorrectly fused."
        )
        self.lbl_waterz_threshold = QLabel("0.85")
        self.lbl_waterz_threshold.setMinimumWidth(36)
        row_w.addWidget(self.slider_waterz_threshold, 1)
        row_w.addWidget(self.lbl_waterz_threshold)
        self.l_affinity_waterz.addLayout(row_w)
        self.slider_waterz_threshold.valueChanged.connect(self._on_waterz_threshold_slider_changed)

        self.l_affinity_waterz.addWidget(QLabel("Watershed seed spacing (pixels)"))
        row_s = QHBoxLayout()
        self.slider_seed_distance = QSlider(Qt.Horizontal)
        self.slider_seed_distance.setRange(8, 128)
        self.slider_seed_distance.setValue(48)
        self.slider_seed_distance.setSingleStep(2)
        self.slider_seed_distance.setPageStep(8)
        self.slider_seed_distance.setToolTip(
            "maximum_filter size for seeds. Larger → fewer seeds → larger initial fragments."
        )
        self.lbl_seed_distance = QLabel("48")
        self.lbl_seed_distance.setMinimumWidth(36)
        row_s.addWidget(self.slider_seed_distance, 1)
        row_s.addWidget(self.lbl_seed_distance)
        self.l_affinity_waterz.addLayout(row_s)
        self.slider_seed_distance.valueChanged.connect(self._on_seed_distance_slider_changed)

        self.chk_waterz_merge = QCheckBox("Run waterz agglomeration after watershed")
        self.chk_waterz_merge.setChecked(True)
        self.chk_waterz_merge.setToolTip(
            "If unchecked, keep watershed fragments only (no waterz; useful if waterz is not installed)."
        )
        self.l_affinity_waterz.addWidget(self.chk_waterz_merge)
        self.chk_waterz_merge.stateChanged.connect(self._debounced_refresh_everything_seg)

        self.chk_enable_everything3d = QCheckBox("Enable Everything-3D for 3D volumes")
        self.chk_enable_everything3d.setChecked(False)
        self.chk_enable_everything3d.setToolTip(
            "Unchecked: Everything only segments the current 2D slice of a 3D image. "
            "Checked: run direct 3D affinity + watershed/waterz segmentation."
        )
        self.l_affinity_waterz.addWidget(self.chk_enable_everything3d)
        self.chk_enable_everything3d.stateChanged.connect(self._on_enable_everything3d_changed)

        self.g_affinity_waterz.setLayout(self.l_affinity_waterz)
        container_layout_auto.addWidget(self.g_affinity_waterz)

    def _on_waterz_threshold_slider_changed(self, value: int):
        self.lbl_waterz_threshold.setText(f"{value / 100.0:.2f}")
        self._debounced_refresh_everything_seg()

    def _on_seed_distance_slider_changed(self, value: int):
        self.lbl_seed_distance.setText(str(int(value)))
        self._debounced_refresh_everything_seg()

    def _on_enable_everything3d_changed(self, _state: int):
        self._reset_everything_cache()
        self._debounced_refresh_everything_seg()

    @qdebounced(timeout=280)
    def _debounced_refresh_everything_seg(self, *args):
        if not self.rb_auto.isChecked():
            return
        if self.UniSPAC2D_model is None:
            return
        if self.image_layer is None or self.label_layer is None:
            return
        if not self._has_everything_cache():
            return
        try:
            if self.is_active:
                self._save_history()
            prediction = self.predict_everything(force_new_affinity=False)
            with self._suppress_label_paint_undo_hook():
                if self._is_everything_3d_enabled():
                    self.label_layer.data = prediction
                elif self.image_layer.ndim == 2:
                    self.label_layer.data = prediction
                elif self._is_grayscale_3d_volume():
                    z = int(self.viewer.cursor.position[0])
                    self.label_layer.data[z] = prediction
            self.label_layer.refresh()
        except Exception as exc:
            show_warning(f"Everything segmentation refresh failed: {exc}")

    def _affinity_seg_kwargs_from_ui(self):
        return {
            "waterz_threshold": self.slider_waterz_threshold.value() / 100.0,
            "min_seed_distance": int(self.slider_seed_distance.value()),
            "use_waterz_agglomerate": self.chk_waterz_merge.isChecked(),
        }

    def _reset_everything_cache(self):
        self._everything_aff_crop = None
        self._everything_aff_z = None
        self._everything_aff_volume = None

    def _has_everything_cache(self):
        if self._is_everything_3d_enabled():
            return self._everything_aff_volume is not None
        return self._everything_aff_crop is not None

    def _is_grayscale_3d_volume(self):
        return self.image_layer is not None and self.image_layer.ndim == 3 and not getattr(self.image_layer, "rgb", False)

    def _is_everything_3d_enabled(self):
        return self._is_grayscale_3d_volume() and self.chk_enable_everything3d.isChecked()

    def on_segmentation_mode_changed(self):
        if self.rb_semantic.isChecked():
            self.segmentation_mode = SegmentationMode.SEMANTIC
        if self.rb_instance.isChecked():
            self.segmentation_mode = SegmentationMode.INSTANCE


    def on_everything_mode_checked(self):
        if self.rb_auto.isChecked():
            self.rb_semantic.setEnabled(False)
            self.rb_semantic.setChecked(False)
            self.rb_semantic.setStyleSheet("color: gray")
            self.rb_instance.setChecked(True)
            self.scroll_area_auto.show()
            self.btn_activate.setText("Run")
        else:
            self.rb_semantic.setEnabled(True)
            self.rb_semantic.setChecked(True)
            self.rb_instance.setEnabled(False)
            self.rb_instance.setStyleSheet("color: gray")

            self.rb_semantic.setEnabled(True)
            self.rb_instance.setChecked(False)
            self.rb_semantic.setStyleSheet("")
            self.scroll_area_auto.hide()
            self.btn_activate.setText("Activate")
            self._reset_everything_cache()

    def on_image_change(self):
        self._ensure_seg_layer_for_selected_image()
        # image_name = self.cb_image_layers.currentText()
        # if image_name != "" and self.viewer.layers[image_name].ndim > 2:
        #     self.rb_auto.setEnabled(False)
        #     self.rb_auto.setChecked(False)
        #     self.rb_click.setChecked(True)
        #     self.rb_auto.setStyleSheet("color: gray")
        # else:
        #     self.rb_auto.setEnabled(True)
        #     self.rb_auto.setStyleSheet("")
        self._check_activate_btn()

    def init_model_type_combobox(self):
        self.update_model_type_combobox()

    def update_model_type_combobox(self):
        model_types = list(UniSPAC_MODELS.keys())
        entries = []
        for name in model_types:
            if name == self.loaded_model:
                entries.append("{} (Loaded)".format(name))
            else:
                entries.append(name)
        self.cb_model_type.clear()
        self.cb_model_type.addItems(entries)
        if self.loaded_model is not None:
            loaded_model_index = self.cb_model_type.findText("{} (Loaded)".format(self.loaded_model))
            self.cb_model_type.setCurrentIndex(loaded_model_index)


    def _set_model_load_status(self, key, loaded, filename=None, message=None):
        if key not in self.model_load_status:
            return
        if filename is not None:
            filename = Path(filename).name
        elif self.model_load_status[key]["filename"] is not None:
            filename = self.model_load_status[key]["filename"]

        if message is None:
            message = "Loaded" if loaded else "Not loaded"

        self.model_load_status[key] = {
            "loaded": bool(loaded),
            "filename": filename,
            "message": str(message),
        }
        self._refresh_model_status_labels()

    def _format_model_status_text(self, key, label):
        status = self.model_load_status[key]
        filename = status["filename"] if status["filename"] is not None else "None"
        return "{}: {} ({})".format(label, status["message"], filename)

    def _refresh_model_status_labels(self):
        self.label_model_status_2d.setText(self._format_model_status_text("2d", "2D model"))
        self.label_model_status_3d.setText(self._format_model_status_text("3d", "3D model"))

    def _update_trace_status_indicator(self, active):
        active = bool(active)
        if getattr(self, "_shift_trace_active", None) == active:
            return
        self._shift_trace_active = active
        if active:
            self.label_trace_status.setText("Shift held: tracing mode active. Click to run 3D tracing.")
            self.label_trace_status.setStyleSheet(
                "color: #0b5d1e; font-weight: bold; background-color: #e9f8ec; padding: 1px 5px; "
                "border-radius: 3px; border: 1px solid #39b54a;"
            )
        else:
            self.label_trace_status.setText("Shift released: normal 2D interaction mode.")
            self.label_trace_status.setStyleSheet(
                "color: #666666; background-color: #f5f5f5; padding: 1px 5px; border-radius: 3px;"
            )

    def eventFilter(self, obj, event):
        event_type = event.type()
        if event_type == QtCore.QEvent.KeyPress and event.key() == Qt.Key_Shift:
            self._update_trace_status_indicator(True)
        elif event_type == QtCore.QEvent.KeyRelease and event.key() == Qt.Key_Shift:
            self._update_trace_status_indicator(False)
        elif event_type in (QtCore.QEvent.ApplicationDeactivate, QtCore.QEvent.WindowDeactivate):
            self._update_trace_status_indicator(False)
        return super().eventFilter(obj, event)

    def init_trace_slices_type_combobox(self):
        trace_slices_type = ['8','16','24']
        self.trace_slices_type.clear()
        self.trace_slices_type.addItems(trace_slices_type)

        self.trace_slices_type.currentTextChanged.connect(self.on_trace_slices_type_combobox_change)

    def on_trace_slices_type_combobox_change(self):
        trace_slices_type = ['8','16','24']
        self.trace_slices = int(trace_slices_type[self.trace_slices_type.currentIndex()])
        # print(self.trace_slices)


    def init_comboboxes(self):
        for combobox_dict in self.comboboxes:
            # If current active layer is of the same type of layer that the combobox accepts then set it as selected layer in the combobox.
            active_layer = self.viewer.layers.selection.active
            if combobox_dict["layer_type"] == "all" or isinstance(active_layer, self.layer_types[combobox_dict["layer_type"]]):
                index = combobox_dict["combobox"].findText(active_layer.name, QtCore.Qt.MatchFixedString)
                if index >= 0:
                    combobox_dict["combobox"].setCurrentIndex(index)

        # Support both older and newer napari layer-list event APIs.
        layers_change_emitter = getattr(self.viewer.events, "layers_change", None)
        if layers_change_emitter is not None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                layers_change_emitter.connect(self._on_layers_changed)
        else:
            for event_name in ("inserted", "removed", "reordered", "changed"):
                emitter = getattr(self.viewer.layers.events, event_name, None)
                if emitter is not None:
                    emitter.connect(self._on_layers_changed)

        selection_events = getattr(self.viewer.layers.selection, "events", None)
        active_emitter = getattr(selection_events, "active", None)
        if active_emitter is not None and hasattr(active_emitter, "connect"):
            active_emitter.connect(self._on_selected_seg_layer_changed)

        # viewer.layer_change event does not inform about layer name changes, so we have to register a separate event to each layer and each layer that will be created

        # Register an event to all existing layers
        for layer_name in self.get_layer_names():
            layer = self.viewer.layers[layer_name]

            @layer.events.name.connect
            def _on_rename(name_event):
                self._on_layers_changed()

        # Register an event to all layers that will be created
        @self.viewer.layers.events.inserted.connect
        def _on_insert(event):
            layer = event.value

            @layer.events.name.connect
            def _on_rename(name_event):
                self._on_layers_changed()

        self._init_comboboxes_callback()

    def _on_layers_changed(self, event=None):
        for combobox_dict in self.comboboxes:
            layer = combobox_dict["combobox"].currentText()
            layers = self.get_layer_names(combobox_dict["layer_type"])
            combobox_dict["combobox"].clear()
            combobox_dict["combobox"].addItems(layers)
            index = combobox_dict["combobox"].findText(layer, QtCore.Qt.MatchFixedString)
            if index >= 0:
                combobox_dict["combobox"].setCurrentIndex(index)
        self._on_layers_changed_callback()

    def get_layer_names(self, type="all", exclude_hidden=True):
        layers = self.viewer.layers
        filtered_layers = []
        for layer in layers:
            if (type == "all" or isinstance(layer, self.layer_types[type])) and ((not exclude_hidden) or (exclude_hidden and "<hidden>" not in layer.name)):
                filtered_layers.append(layer.name)
        return filtered_layers

    def _init_comboboxes_callback(self):
        self._ensure_seg_layer_for_selected_image()
        self._check_activate_btn()
        self.on_image_change()

    def _on_layers_changed_callback(self):
        self._check_activate_btn()
        if (self.image_layer is not None and self.image_layer not in self.viewer.layers) or (self.label_layer is not None and self.label_layer not in self.viewer.layers):
            self._deactivate()

    def _on_selected_seg_layer_changed(self, event=None):
        label_layer = self._current_selected_seg_layer()
        if label_layer is not None:
            self._sync_label_data_undo_cache(label_layer)
        self._update_undo_button_state()

    def _check_activate_btn(self):
        if (
            self.cb_image_layers.currentText() != ""
            and self.cb_label_layers.currentText() != ""
            and self.is_2d_model_loaded
            and self._selected_layers_have_matching_dims()
        ):
            self.btn_activate.setEnabled(True)
        else:
            self.btn_activate.setEnabled(False)
        self._connect_label_paint_undo_hook()
        self._update_undo_button_state()

    def _default_seg_layer_name(self, image_layer):
        return "{}_seg".format(image_layer.name)

    def _label_shape_for_image_layer(self, image_layer):
        image_data = np.asarray(image_layer.data)
        if getattr(image_layer, "rgb", False):
            return image_data.shape[:-1]
        return image_data.shape

    def _ensure_seg_layer_for_selected_image(self):
        image_name = self.cb_image_layers.currentText()
        if image_name == "" or image_name not in self.viewer.layers:
            return

        image_layer = self.viewer.layers[image_name]
        if not isinstance(image_layer, self.layer_types["image"]):
            return

        seg_layer_name = self._default_seg_layer_name(image_layer)
        label_layer_name = self.cb_label_layers.currentText()
        if seg_layer_name not in self.viewer.layers:
            seg_shape = self._label_shape_for_image_layer(image_layer)
            seg_layer = self.viewer.add_labels(
                np.zeros(seg_shape, dtype=np.uint16),
                name=seg_layer_name,
            )
            seg_layer.scale = np.array(image_layer.scale)
            seg_layer.translate = np.array(image_layer.translate)
            seg_layer.affine = image_layer.affine

        index = self.cb_label_layers.findText(seg_layer_name, QtCore.Qt.MatchFixedString)
        if index >= 0:
            self.cb_label_layers.setCurrentIndex(index)

    def _selected_layers_have_matching_dims(self):
        image_name = self.cb_image_layers.currentText()
        label_name = self.cb_label_layers.currentText()
        if image_name == "" or label_name == "":
            return False

        image_layer = self.viewer.layers[image_name]
        label_layer = self.viewer.layers[label_name]
        return image_layer.ndim == label_layer.ndim

    def _sort_checkpoint_candidates(self, paths):
        return sorted(
            paths,
            key=lambda p: (0 if "best_in_val" in p.name.lower() else 1, p.name.lower()),
        )

    def _pick_single_checkpoint_from_candidates(self, paths, label):
        if not paths:
            return None
        ordered = self._sort_checkpoint_candidates(paths)
        chosen = ordered[0]
        if len(paths) > 1:
            show_warning(
                "Multiple {} checkpoint files in folder; using {}.".format(label, chosen.name)
            )
        return chosen

    def _scan_checkpoint_directory(self, folder):
        folder = Path(folder).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError("Not a directory: {}.".format(folder))

        candidates_2d = []
        candidates_3d = []
        unknown = []

        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _CHECKPOINT_SUFFIXES:
                continue
            role = self._infer_checkpoint_role(path)
            if role == "weights_2d":
                candidates_2d.append(path)
            elif role == "weights_3d":
                candidates_3d.append(path)
            elif role == "unknown":
                try:
                    unknown.append(str(path.relative_to(folder)))
                except ValueError:
                    unknown.append(path.name)

        return candidates_2d, candidates_3d, unknown

    def _configure_checkpoints_from_directory(self, folder):
        folder = Path(folder).expanduser().resolve()
        self._checkpoint_scan_root = folder
        candidates_2d, candidates_3d, unknown = self._scan_checkpoint_directory(folder)
        ordered_2d = self._sort_checkpoint_candidates(candidates_2d)
        picked_2d = ordered_2d[0] if ordered_2d else None
        picked_3d = self._pick_single_checkpoint_from_candidates(candidates_3d, "segEM3d")

        if picked_2d is None:
            raise ValueError(
                "No segEM2d checkpoint (*.model, *.ckpt, *.pth, *.pt) found in {}.".format(folder)
            )

        self.selected_checkpoint_paths["weights_2d"] = picked_2d
        self.selected_checkpoint_paths["weights_3d"] = picked_3d
        search_dirs = [folder]
        search_dirs.extend(Path(path).parent for path in ordered_2d)
        if picked_3d is not None:
            search_dirs.append(Path(picked_3d).parent)
        self.checkpoint_search_dirs = [str(path) for path in dict.fromkeys(search_dirs)]
        self.available_2d_checkpoint_paths = ordered_2d
        self._refresh_2d_checkpoint_selector()

        if unknown:
            show_warning(
                "Ignored unrecognized checkpoint file(s): {}.".format(", ".join(unknown))
            )

    def _select_checkpoint_directory(self):
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select UniSPAC checkpoint folder",
            self._checkpoint_dialog_start_dir(),
        )
        return directory if directory else None

    def _configure_and_load_checkpoint_directory(self, directory, *, notify=True):
        self._configure_checkpoints_from_directory(directory)
        self._load_model_from_checkpoints(notify=notify)
        self.update_model_type_combobox()
        self.cb_checkpoint_2d.setEnabled(bool(self.available_2d_checkpoint_paths) and not self.is_active)
        self._check_activate_btn()

    def _load_model_from_folder(self):
        self.cb_model_type.setEnabled(False)
        self.btn_load_model_folder.setEnabled(False)
        self.cb_checkpoint_2d.setEnabled(False)
        try:
            directory = self._select_checkpoint_directory()
            if directory is None:
                show_warning("Checkpoint folder selection was cancelled.")
                return
            self._configure_and_load_checkpoint_directory(directory)
            self._append_click_history(
                "button",
                "load_checkpoint_folder",
                detail=self._selected_checkpoint_summary(),
            )
            show_info("Loaded checkpoint file(s): {}.".format(self._selected_checkpoint_summary()))
        except (FileNotFoundError, ValueError) as exc:
            show_warning(str(exc))
        finally:
            self.update_model_type_combobox()
            self.cb_model_type.setEnabled(True)
            self.btn_load_model_folder.setEnabled(True)
            self.cb_checkpoint_2d.setEnabled(bool(self.available_2d_checkpoint_paths) and not self.is_active)
            self._check_activate_btn()

    def _apply_activate_label_layer_mode_guard(self):
        """Force labels layer to pan/zoom while UniSPAC is active to avoid accidental fill/paint."""
        if self.label_layer is None:
            return
        try:
            mode = str(self.label_layer.mode)
        except Exception:
            return
        self._label_mode_before_activate = mode
        if mode == "pan_zoom":
            return
        try:
            self.label_layer.mode = "pan_zoom"
        except Exception:
            return
        show_info(
            "Labels layer switched to pan/zoom during Activate (paint/fill/erase disabled). "
            "Deactivate UniSPAC to restore the previous labels tool."
        )

    def _restore_label_layer_mode_after_deactivate(self):
        saved = self._label_mode_before_activate
        self._label_mode_before_activate = None
        if saved is None or self.label_layer is None:
            return
        if self.label_layer not in self.viewer.layers:
            return
        try:
            self.label_layer.mode = saved
        except Exception:
            pass

    def _activate(self):
        self.btn_activate.setEnabled(False)
        if not self.is_active:
            self.image_name = self.cb_image_layers.currentText()
            self.image_layer = self.viewer.layers[self.cb_image_layers.currentText()]
            self.label_layer = self.viewer.layers[self.cb_label_layers.currentText()]
            if self.image_layer.ndim != self.label_layer.ndim:
                show_warning(
                    "Selected image and labels layers must have the same dimensionality."
                )
                self.btn_activate.setEnabled(True)
                return
            self.label_layer_changes = None
            # Fixes shape adjustment by napari
            if self.image_layer.ndim == 3:
                self.image_layer_affine_scale = self.image_layer.affine.scale
                self.image_layer_scale = self.image_layer.scale
                self.image_layer_scale_factor = self.image_layer.scale_factor
                self.label_layer_affine_scale = self.label_layer.affine.scale
                self.label_layer_scale = self.label_layer.scale
                self.label_layer_scale_factor = self.label_layer.scale_factor
                self.image_layer.affine.scale = np.array([1, 1, 1])
                self.image_layer.scale = np.array([1, 1, 1])
                self.image_layer.scale_factor = 1
                self.label_layer.affine.scale = np.array([1, 1, 1])
                self.label_layer.scale = np.array([1, 1, 1])
                self.label_layer.scale_factor = 1
                pos = self.viewer.dims.point
                self.viewer.dims.set_point(0, 0)
                self.viewer.dims.set_point(0, pos[0])
                self.viewer.reset_view()

            if self.image_layer.ndim != 2 and self.image_layer.ndim != 3:
                raise RuntimeError("Only 2D and 3D images are supported.")

            if self.image_layer.ndim == 2:
                self.sam_logits = None
            else:
                self.sam_logits = [None] * self.image_layer.data.shape[0]

            if self.rb_click.isChecked():
                self.annotator_mode = AnnotatorMode.CLICK
                # self.rb_bbox.setEnabled(False)
                self.rb_auto.setEnabled(False)
                # self.rb_bbox.setStyleSheet("color: gray")
                self.rb_auto.setStyleSheet("color: gray")
            # elif self.rb_bbox.isChecked():
            #     self.annotator_mode = AnnotatorMode.BBOX
            #     self.rb_click.setEnabled(False)
            #     self.rb_auto.setEnabled(False)
            #     self.rb_click.setStyleSheet("color: gray")
            #     self.rb_auto.setStyleSheet("color: gray")
            elif self.rb_auto.isChecked():
                self.annotator_mode = AnnotatorMode.AUTO
                self.rb_click.setEnabled(True)
                # self.rb_bbox.setEnabled(False)
                # self.rb_click.setStyleSheet("color: gray")
                # self.rb_bbox.setStyleSheet("color: gray")
            else:
                raise RuntimeError("Annotator mode not implemented.")

            if self.annotator_mode != AnnotatorMode.AUTO:
                self.is_active = True
                self.btn_activate.setText("Deactivate")
                self.btn_load_model_folder.setEnabled(False)
                self.cb_checkpoint_2d.setEnabled(False)
                self.cb_model_type.setEnabled(False)
                self.cb_image_layers.setEnabled(False)
                self.cb_label_layers.setEnabled(False)
                self.btn_mode_switch.setEnabled(True)
                self.btn_clear_slice_prompts.setEnabled(True)
                self.check_prev_mask.setEnabled(False)
                self.check_auto_inc_bbox.setEnabled(True)
                self.check_auto_inc_bbox.setChecked(True)
                self.btn_mode_switch.setText("Switch to BBox Mode")
                self.annotator_mode = AnnotatorMode.CLICK
                selected_layer = None
                if self.viewer.layers.selection.active != self.points_layer:
                    selected_layer = self.viewer.layers.selection.active
                # Match viewer world ndim so VispyShapesLayer._on_matrix_change does not
                # index _world_to_layer_units_scale with dims_displayed like [1,2] on a 2D layer.
                self.bbox_layer = self.viewer.add_shapes(
                    name=self.bbox_layer_name, ndim=self.image_layer.ndim
                )
                if selected_layer is not None:
                    self.viewer.layers.selection.active = selected_layer
                if self.image_layer.ndim == 3:
                    self.check_auto_inc_bbox.setChecked(False)
                    # This "fixes" the problem that the first drawn bbox is not visible.
                    self.update_bbox_layer({}, bbox_tmp=[[self.viewer.dims.current_step[0], 0, 0], [self.viewer.dims.current_step[0], 0, 10], [self.viewer.dims.current_step[0], 10, 10], [self.viewer.dims.current_step[0], 10, 0]])
                    self.update_bbox_layer({}, bbox_tmp=None)
                    self.viewer.dims.set_point(0, 0)
                    self.viewer.dims.set_point(0, pos[0])
                self.bbox_layer.editable = False
                self.bbox_first_coords = None
                self.prev_segmentation_mode = SegmentationMode.SEMANTIC

                if self.image_layer.ndim == 2:
                    self.point_size = int(np.min(self.image_layer.data.shape[:2]) / 100)
                    if self.point_size == 0:
                        self.point_size = 1
                    self.bbox_edge_width = 10
                else:
                    self.point_size = 2
                    self.bbox_edge_width = 1
                self.le_point_size.setText(str(self.point_size))
                self.le_bbox_edge_width.setText(str(self.bbox_edge_width))

            if self.rb_semantic.isChecked():
                self.segmentation_mode = SegmentationMode.SEMANTIC
                # self.rb_instance.setEnabled(False)
                # self.rb_instance.setStyleSheet("color: gray")
            elif self.rb_instance.isChecked():
                self.segmentation_mode = SegmentationMode.INSTANCE
                # self.rb_semantic.setEnabled(False)
                # self.rb_semantic.setStyleSheet("color: gray")
            else:
                raise RuntimeError("Segmentation mode not implemented.")

            if self.annotator_mode == AnnotatorMode.CLICK or self.annotator_mode == AnnotatorMode.BBOX:
                self.create_label_color_mapping()
                self._apply_activate_label_layer_mode_guard()

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    self._history_limit = self.label_layer._history_limit
                self._sync_label_data_undo_cache(self.label_layer)

                self.image_layer.events.contrast_limits.connect(qdebounced(self.on_contrast_limits_change, timeout=1000))

                self.set_image()
                self.update_points_layer(None)

                self._reset_online_learning_session()
                self._setup_online_learning_hooks()

                self.viewer.mouse_drag_callbacks.append(self.callback_click)
                self.viewer.keymap['Delete'] = self.on_delete
                self.label_layer.keymap['Control-Z'] = self.on_undo
                self.label_layer.keymap['Control-Shift-Z'] = self.on_redo
                self._connect_label_paint_undo_hook()
                self._append_click_history(
                    "button",
                    "activate_click_mode",
                    neuron_label=int(self.label_layer.selected_label),
                    detail="annotator=click",
                )

            elif self.annotator_mode == AnnotatorMode.AUTO:
                self.set_image()
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    self._history_limit = self.label_layer._history_limit
                self._sync_label_data_undo_cache(self.label_layer)
                self.label_layer.keymap["Control-Z"] = self.on_undo
                self.label_layer.keymap["Control-Shift-Z"] = self.on_redo
                self._connect_label_paint_undo_hook()
                self._save_history()
                try:
                    prediction = self.predict_everything(force_new_affinity=True)
                except Exception as exc:
                    self.remove_all_widget_callbacks(self.label_layer)
                    self._disconnect_label_paint_undo_hook()
                    self._sync_label_data_undo_cache(self.label_layer)
                    show_warning(f"Everything segmentation failed: {exc}")
                    self.btn_activate.setEnabled(True)
                    return
                with self._suppress_label_paint_undo_hook():
                    if self._is_everything_3d_enabled():
                        self.label_layer.data = prediction
                    elif self.image_layer.ndim == 2:
                        self.label_layer.data = prediction
                    elif self._is_grayscale_3d_volume():
                        index_slice = int(self.viewer.cursor.position[0])
                        self.label_layer.data[index_slice] = prediction
                self.label_layer.refresh()
                self.create_label_color_mapping()
                self._apply_activate_label_layer_mode_guard()
                self.is_active = True
                self.btn_activate.setText("Deactivate")
                self.btn_load_model_folder.setEnabled(False)
                self.cb_checkpoint_2d.setEnabled(False)
                self.cb_model_type.setEnabled(False)
                self.cb_image_layers.setEnabled(False)
                self.cb_label_layers.setEnabled(False)
                self.btn_mode_switch.setEnabled(False)
                self.btn_clear_slice_prompts.setEnabled(False)
                self.check_prev_mask.setEnabled(False)
                self.check_auto_inc_bbox.setEnabled(False)
                self.image_layer.events.contrast_limits.connect(
                    qdebounced(self.on_contrast_limits_change, timeout=1000)
                )
                self._reset_online_learning_session()
                self._setup_online_learning_hooks()
                self._append_click_history(
                    "button",
                    "activate_everything",
                    detail="everything_segmentation_applied",
                )
        else:
            _deact_label = None
            if self.label_layer is not None:
                try:
                    _deact_label = int(self.label_layer.selected_label)
                except (TypeError, ValueError):
                    _deact_label = None
            self._append_click_history("button", "deactivate", neuron_label=_deact_label)
            self._deactivate()
        self.btn_activate.setEnabled(True)
        self._update_undo_button_state()

    def _deactivate(self):
        self._disconnect_online_learning_hooks()
        self._restore_label_layer_mode_after_deactivate()
        self.is_active = False
        self._reset_online_learning_session()
        self.btn_activate.setText("Activate")
        self.btn_load_model_folder.setEnabled(True)
        self.cb_checkpoint_2d.setEnabled(bool(self.available_2d_checkpoint_paths))
        self.cb_model_type.setEnabled(True)
        self.cb_image_layers.setEnabled(True)
        self.cb_label_layers.setEnabled(True)
        self.btn_mode_switch.setEnabled(False)
        self.btn_mode_switch.setText("Switch to BBox Mode")
        self.btn_clear_slice_prompts.setEnabled(False)
        self.check_prev_mask.setEnabled(False)
        self.check_auto_inc_bbox.setEnabled(False)
        self.prev_segmentation_mode = SegmentationMode.SEMANTIC
        self.annotator_mode = AnnotatorMode.CLICK

        # Undo: Fixes shape adjustment by napari  # TODO: Not working correctly atm
        # self.image_layer.affine.scale = self.image_layer_affine_scale
        # self.image_layer.scale = self.image_layer_scale
        # self.image_layer.scale_factor = self.image_layer_scale_factor
        # self.label_layer.affine.scale = self.label_layer_affine_scale
        # self.label_layer.scale = self.label_layer_scale
        # self.label_layer.scale_factor = self.label_layer_scale_factor
        # self.image_layer.refresh()
        # self.label_layer.refresh()

        self.remove_all_widget_callbacks(self.viewer)
        if self.label_layer is not None:
            self._disconnect_label_paint_undo_hook()
            self.remove_all_widget_callbacks(self.label_layer)
        if self.points_layer is not None and self.points_layer in self.viewer.layers:
            self.viewer.layers.remove(self.points_layer)
        if self.bbox_layer is not None and self.bbox_layer in self.viewer.layers:
            self.viewer.layers.remove(self.bbox_layer)
        self.image_name = None
        self.image_layer = None
        self.label_layer = None
        self.label_layer_changes = None
        self.points_layer = None
        self.bbox_layer = None
        self.bbox_first_coords = None
        self.annotator_mode = AnnotatorMode.NONE
        self.points = defaultdict(list)
        self.bboxes = defaultdict(list)
        self.point_label = None
        self.sam_logits = None
        self._reset_everything_cache()
        self._reset_interactive_teacher_cache()
        self.rb_click.setEnabled(True)
        self.rb_auto.setEnabled(True)
        self.rb_click.setStyleSheet("")
        self.rb_auto.setStyleSheet("")
        self.rb_semantic.setEnabled(True)
        self.rb_instance.setEnabled(True)
        self.rb_semantic.setStyleSheet("")
        self.rb_instance.setStyleSheet("")
        self._sync_label_data_undo_cache(self._current_selected_seg_layer())
        self._update_undo_button_state()
        self._register_middle_pick_label_callback()
        self._connect_label_paint_undo_hook()

    def _switch_mode(self):
        if self.annotator_mode == AnnotatorMode.CLICK:
            self.btn_mode_switch.setText("Switch to Click Mode")
            self.annotator_mode = AnnotatorMode.BBOX
            self.rb_semantic.setEnabled(False)
            self.rb_semantic.setChecked(False)
            self.rb_instance.setChecked(True)
            self.rb_semantic.setStyleSheet("color: gray")
            self.prev_segmentation_mode = self.segmentation_mode
            self.segmentation_mode = SegmentationMode.INSTANCE
        else:
            self.btn_mode_switch.setText("Switch to BBox Mode")
            self.annotator_mode = AnnotatorMode.CLICK
            self.rb_semantic.setEnabled(True)
            self.rb_semantic.setStyleSheet("")
            self.segmentation_mode = self.prev_segmentation_mode
            if self.segmentation_mode == SegmentationMode.SEMANTIC:
                self.rb_semantic.setChecked(True)
            else:
                self.rb_instance.setChecked(True)

    def create_label_color_mapping(self, num_labels=1000):
        if self.label_layer is not None:
            self.label_color_mapping = {"label_mapping": {}, "color_mapping": {}}
            for label in range(num_labels):
                color = self.label_layer.get_color(label)
                self.label_color_mapping["label_mapping"][label] = color
                self.label_color_mapping["color_mapping"][str(color)] = label

    def _get_or_create_label_color(self, label):
        if self.label_color_mapping is None:
            self.create_label_color_mapping()
        if label not in self.label_color_mapping["label_mapping"]:
            color = self.label_layer.get_color(label)
            self.label_color_mapping["label_mapping"][label] = color
            self.label_color_mapping["color_mapping"][str(color)] = label
        return self.label_color_mapping["label_mapping"][label]

    def _click_history_csv_path(self):
        day = datetime.now().strftime("%Y-%m-%d")
        return Path.cwd() / "click_history【{}】.csv".format(day)

    def _append_click_history(
        self,
        interaction_category,
        action_type,
        neuron_label=None,
        coords=None,
        detail="",
    ):
        """Log an effective user interaction. interaction_category groups prompts vs buttons vs hotkeys."""
        if not self.check_save_click_history.isChecked():
            return
        path = self._click_history_csv_path()
        label_str = ""
        if neuron_label is not None:
            try:
                label_str = str(int(neuron_label))
            except (TypeError, ValueError):
                label_str = str(neuron_label)
        if coords is None:
            coord_str = ""
        else:
            coord_str = ",".join(str(int(c)) for c in np.asarray(coords, dtype=np.int64).ravel())
        row = [
            datetime.now().isoformat(timespec="seconds"),
            interaction_category,
            action_type,
            label_str,
            coord_str,
            detail if detail is not None else "",
            self.cb_image_layers.currentText(),
            self.cb_label_layers.currentText(),
        ]
        fieldnames = [
            "timestamp",
            "interaction_category",
            "action_type",
            "neuron_label",
            "coords",
            "detail",
            "image_layer",
            "labels_layer",
        ]
        try:
            is_new = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if is_new:
                    w.writerow(fieldnames)
                w.writerow(row)
        except OSError as exc:
            show_warning("Could not write click history CSV: {}".format(exc))

    def _register_middle_pick_label_callback(self):
        """Middle-button label pick works even when UniSPAC is not activated."""
        if self.callback_middle_pick_label not in self.viewer.mouse_drag_callbacks:
            self.viewer.mouse_drag_callbacks.append(self.callback_middle_pick_label)

    def _resolve_label_layer_for_canvas_pick(self):
        """Layer used for canvas label pick: active Labels layer first, then session/combobox layer."""
        active_layer = self.viewer.layers.selection.active
        if isinstance(active_layer, self.layer_types["labels"]) and active_layer in self.viewer.layers:
            return active_layer
        if self.label_layer is not None and self.label_layer in self.viewer.layers:
            return self.label_layer
        lbl_name = self.cb_label_layers.currentText()
        if lbl_name and lbl_name in self.viewer.layers:
            label_layer = self.viewer.layers[lbl_name]
            if isinstance(label_layer, self.layer_types["labels"]):
                return label_layer
        return None

    def _pick_label_from_viewer_canvas_event(self, event, label_layer):
        data_coordinates = label_layer.world_to_data(event.position)
        coords = np.round(data_coordinates).astype(int)
        if np.any(coords < 0) or np.any(coords >= np.asarray(label_layer.data.shape)):
            return
        picked_label = int(label_layer.data[slicer(label_layer.data, coords)])
        label_layer.selected_label = picked_label
        self._append_click_history("canvas_pick_label", "pick_label", picked_label, coords)

    def callback_middle_pick_label(self, layer, event):
        # Vispy / napari: left=1, right=2, middle=3
        if event.button != 3:
            yield
            return
        label_layer = self._resolve_label_layer_for_canvas_pick()
        if label_layer is None:
            yield
            return
        self._pick_label_from_viewer_canvas_event(event, label_layer)
        yield

    def callback_click(self, layer, event):
        # Middle-click label picking is handled by callback_middle_pick_label in all modes.
        if event.button == 3:
            yield
            return
        if (
            not self.is_active
            or self.image_layer is None
            or self.label_layer is None
            or self.image_layer not in self.viewer.layers
            or self.label_layer not in self.viewer.layers
        ):
            yield
            return
        data_coordinates = self.image_layer.world_to_data(event.position)
        coords = np.round(data_coordinates).astype(int)
        modifiers = getattr(event, "modifiers", ()) or ()
        has_shift_in_event = any(
            modifier == SHIFT or str(modifier).lower() == "shift"
            for modifier in modifiers
        )
        has_shift = bool(self._shift_trace_active) or has_shift_in_event
        if self.annotator_mode == AnnotatorMode.CLICK:
            if has_shift:
                selected_label = int(self.label_layer.selected_label)
                if selected_label <= 0:
                    show_warning("Shift-click tracing requires the current selected label to be greater than 0.")
                    yield
                    return

                if event.button == 1:
                    self.trace_neuron(direction=1, trace_slices=self.trace_slices, start_coords=coords)
                    yield
                    return
                if event.button in (2, 3):
                    self.trace_neuron(direction=0, trace_slices=self.trace_slices, start_coords=coords)
                    yield
                    return

                yield
                return

            if event.button == 1:
                self.do_point_click(coords, 1)
                yield
            elif event.button == 2:
                self.do_point_click(coords, 0)
                yield
            # elif event.button == 1 and self.points_layer is not None and len(self.points_layer.data) > 0:
            #     # Find the closest point to the mouse click
            #     distances = np.linalg.norm(self.points_layer.data - coords, axis=1)
            #     closest_point_idx = np.argmin(distances)
            #     closest_point_distance = distances[closest_point_idx]

            #     # Select the closest point if it's within self.point_size pixels of the click
            #     if closest_point_distance <= self.point_size:
            #         self.points_layer.selected_data = {closest_point_idx}
            #     else:
            #         self.points_layer.selected_data = set()
            #     yield
    def on_delete(self, layer):
        selected_points = list(self.points_layer.selected_data)
        if len(selected_points) > 0:
            self._save_history()
            self.points_layer.data = np.delete(self.points_layer.data, selected_points[0], axis=0)
            deleted_point, _ = self.find_changed_point(self.old_points, self.points_layer.data)
            label = self.find_point_label(deleted_point)
            index_to_remove = np.where((self.points[label] == deleted_point).all(axis=1))[0]
            self.points[label] = np.delete(self.points[label], index_to_remove, axis=0).tolist()
            if len(self.points[label]) == 0:
                del self.points[label]
            self.point_label = label
            if self.image_layer.ndim == 2:
                self.sam_logits = None
            elif self.image_layer.ndim == 3:
                self.sam_logits[deleted_point[0]] = None
            else:
                raise RuntimeError("Point deletion not implemented for this dimensionality.")
            self.predict_click(self.points, self.point_label, deleted_point, label)
            self._append_click_history("hotkey", "delete_prompt_point", int(label), deleted_point)
            with self._suppress_label_paint_undo_hook():
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    self.label_layer._save_history(
                        (
                            self.label_layer_changes["indices"],
                            self.label_layer_changes["old_values"],
                            self.label_layer_changes["new_values"],
                        )
                    )

    def on_undo(self, layer):
        self._undo_last_action()

    def on_redo(self, layer):
        self._redo_last_action()

    def on_contrast_limits_change(self):
        self.set_image()

    def normalize(self, data):
        data = np.asarray(data, dtype=np.float32)
        data_min = float(np.min(data))
        data_max = float(np.max(data))
        if data_max <= data_min:
            return np.zeros_like(data, dtype=np.float32)
        return (data - data_min) / np.float32(data_max - data_min)

    def normalize_volume_per_slice(self, volume):
        volume = np.asarray(volume, dtype=np.float32)
        return np.stack([self.normalize(slice_) for slice_ in volume], axis=0)

    def _reset_interactive_teacher_cache(self):
        self._interactive_teacher_cache = None
        self._interactive_teacher_z = None
    
   
    def set_image(self):
        if self.image_layer.ndim == 2:
            ##Set Image to tensor
            image = np.asarray(self.image_layer.data)
            if self.image_layer.rgb:
                image = np.mean(image, axis=-1)  # Expand to 1-channel image

            #Pad to required size
            pad_size_x = 8-(image.shape[0]%8)
            pad_size_y = 8-(image.shape[1]%8)
            image = np.pad(image,((16,pad_size_x+16),(16,pad_size_y+16)),'reflect') 
            image = self.normalize(image)

            # Keep the padded image on CPU so tiled inference leaves more GPU memory for activations.
            self.raw_tensors = torch.as_tensor(image, dtype=torch.float32, device="cpu").unsqueeze(0).unsqueeze(1) # 1*1*H*W
        
        elif self.image_layer.ndim == 3:
            ##Load image
            self.raw_tensors = np.array(self.image_layer.data)
            pad_size_x = 8-(self.image_layer.data.shape[1]%8)
            pad_size_y = 8-(self.image_layer.data.shape[2]%8)
            self.raw_tensors = np.pad(self.raw_tensors,((0,0),(16,pad_size_x+16),(16,pad_size_y+16)),'reflect') 
            # Match the 2D evaluation path more closely by normalizing each z-slice independently.
            self.raw_tensors = self.normalize_volume_per_slice(self.raw_tensors)
            self.raw_tensors = torch.as_tensor(self.raw_tensors,dtype=torch.float, device= 'cpu') 
            self.raw_tensors = self.raw_tensors.unsqueeze(0).unsqueeze(0)

            print("raw shape = {}".format(self.raw_tensors.shape))


        else:
            raise RuntimeError("Only 2D and 3D images are supported.")
        

        self.pad_size_x = pad_size_x
        self.pad_size_y = pad_size_y
        self._reset_everything_cache()
        self._reset_interactive_teacher_cache()


    def do_point_click(self, coords, is_positive):
        # Check if there is already a point at these coordinates
        for label, points in self.points.items():
            if np.any((coords == [item[0] for item in points]).all(1)):
                warnings.warn("There is already a point in this location. This click will be ignored.")
                return

        if is_positive:
            label_layer, _index_slice, slice_coords = self._label_slice_view_from_coords(coords)
            row, col = slice_coords
            if 0 <= row < label_layer.shape[0] and 0 <= col < label_layer.shape[1]:
                existing_label = int(label_layer[row, col])
                if existing_label != 0:
                    show_warning(
                        "Positive prompt ignored because this location is already inside an existing mask."
                    )
                    return

        if self.image_layer.ndim == 2:
            x_size, y_size = self.label_layer.data.shape
            if coords[0] < x_size and coords[0] >= 0 and coords[1] < y_size and coords[1] >= 0:
                selected_label = int(self.label_layer.selected_label)
                if is_positive and selected_label == 0:
                    selected_label = int(np.max(self.label_layer.data)) + 1
                    self.label_layer.selected_label = selected_label
                elif not is_positive:
                    clicked_label = int(self.label_layer.data[coords[0], coords[1]])
                    if selected_label == 0:
                        show_warning("Select a neuron label before using a negative prompt.")
                        return
                    if clicked_label != selected_label:
                        show_warning("Negative prompt ignored because the clicked label does not match the current selected label.")
                        return
                    if self._handle_single_negative_component_deletion(coords, selected_label):
                        self._append_click_history(
                            "canvas_prompt",
                            "negative_erase_component",
                            int(selected_label),
                            coords,
                        )
                        return

                self._save_history()
                self.point_label = selected_label
                self.points[self.point_label].append((coords, is_positive))
                self._append_click_history(
                    "canvas_prompt",
                    "positive" if is_positive else "negative",
                    int(selected_label),
                    coords,
                )
                self.predict_click(self.points, self.point_label, coords, is_positive)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    # self.label_layer._save_history((self.label_layer_changes["indices"], self.label_layer_changes["old_values"], self.label_layer_changes["new_values"]))
        elif self.image_layer.ndim == 3:
            z_size, x_size, y_size = self.label_layer.data.shape
            if coords[0] < z_size and coords[0] >= 0 and coords[1] < x_size and coords[1] >= 0 and coords[2] < y_size and coords[2] >= 0:
                selected_label = int(self.label_layer.selected_label)
                if is_positive and selected_label == 0:
                    selected_label = int(np.max(self.label_layer.data)) + 1
                    self.label_layer.selected_label = selected_label
                elif not is_positive:
                    clicked_label = int(self.label_layer.data[coords[0], coords[1], coords[2]])
                    if selected_label == 0:
                        show_warning("Select a neuron label before using a negative prompt.")
                        return
                    if clicked_label != selected_label:
                        show_warning("Negative prompt ignored because the clicked label does not match the current selected label.")
                        return
                    if self._handle_single_negative_component_deletion(coords, selected_label):
                        self._append_click_history(
                            "canvas_prompt",
                            "negative_erase_component",
                            int(selected_label),
                            coords,
                        )
                        return

                self._save_history()
                self.point_label = selected_label
                self.points[self.point_label].append((coords, is_positive))
                self._append_click_history(
                    "canvas_prompt",
                    "positive" if is_positive else "negative",
                    int(selected_label),
                    coords,
                )
                self.predict_click(self.points, self.point_label, coords, is_positive)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    # self.label_layer._save_history((self.label_layer_changes["indices"], self.label_layer_changes["old_values"], self.label_layer_changes["new_values"]))

    def _label_slice_view_from_coords(self, coords):
        if self.image_layer.ndim == 2:
            return np.asarray(self.label_layer.data), None, (int(coords[0]), int(coords[1]))
        if self.image_layer.ndim == 3:
            index_slice = int(coords[0])
            return np.asarray(self.label_layer.data[index_slice]), index_slice, (int(coords[1]), int(coords[2]))
        raise RuntimeError("Only 2D and 3D images are supported.")

    def _component_prompt_counts_for_slice(self, point_label, index_slice, component_mask):
        positive_count = 0
        negative_count = 0
        prompt_entries = self.points.get(point_label, [])
        h, w = component_mask.shape

        for coords, is_positive in prompt_entries:
            if self.image_layer.ndim == 2:
                row, col = int(coords[0]), int(coords[1])
            else:
                if int(coords[0]) != int(index_slice):
                    continue
                row, col = int(coords[1]), int(coords[2])

            if row < 0 or row >= h or col < 0 or col >= w:
                continue
            if not component_mask[row, col]:
                continue

            if is_positive:
                positive_count += 1
            else:
                negative_count += 1

        return positive_count, negative_count

    def _delete_component_mask_from_click(self, coords, point_label):
        label_layer, index_slice, slice_coords = self._label_slice_view_from_coords(coords)
        current_label_mask = np.asarray(label_layer == point_label, dtype=bool)
        if not np.any(current_label_mask):
            return False

        row, col = slice_coords
        if row < 0 or row >= current_label_mask.shape[0] or col < 0 or col >= current_label_mask.shape[1]:
            return False
        if not current_label_mask[row, col]:
            return False

        labeled = label_cca(current_label_mask.astype(np.uint8), connectivity=1)
        component_id = int(labeled[row, col])
        if component_id <= 0:
            return False

        component_mask = labeled == component_id
        updated_label_layer = np.asarray(label_layer).copy()
        updated_label_layer[component_mask] = 0

        changed_indices = np.where(updated_label_layer != label_layer)
        self.label_layer_changes = {
            "indices": changed_indices,
            "old_values": label_layer[changed_indices],
            "new_values": updated_label_layer[changed_indices],
        }

        with self._suppress_label_paint_undo_hook():
            if self.image_layer.ndim == 2:
                self.label_layer.data = updated_label_layer
            else:
                self.label_layer.data[int(index_slice)] = updated_label_layer

        self.point_label = point_label
        if self.points_layer is not None:
            self.old_points = copy.deepcopy(self.points_layer.data)
        self.label_layer.refresh()
        return True

    def _handle_single_negative_component_deletion(self, coords, point_label):
        label_layer, index_slice, slice_coords = self._label_slice_view_from_coords(coords)
        current_label_mask = np.asarray(label_layer == point_label, dtype=bool)
        if not np.any(current_label_mask):
            return False

        row, col = slice_coords
        if row < 0 or row >= current_label_mask.shape[0] or col < 0 or col >= current_label_mask.shape[1]:
            return False
        if not current_label_mask[row, col]:
            return False

        labeled = label_cca(current_label_mask.astype(np.uint8), connectivity=1)
        component_id = int(labeled[row, col])
        if component_id <= 0:
            return False

        component_mask = labeled == component_id
        positive_count, negative_count = self._component_prompt_counts_for_slice(
            point_label,
            index_slice,
            component_mask,
        )

        if positive_count == 0 and negative_count == 0:
            self._save_history()
            return self._delete_component_mask_from_click(coords, point_label)

        return False


    def predict_click(self, points, point_label, current_point, is_positive):
        self.update_points_layer(points)
        x_coord = None if self.image_layer.ndim == 2 else int(current_point[0])
        prediction = self.predict_UniSPAC(
            points=copy.deepcopy(points.get(point_label, [])),
            labels=None,
            bbox=None,
            x_coord=x_coord,
            point_label=point_label,
        )
        if prediction is None:
            return

        if self.image_layer.ndim == 2:
            label_layer = np.asarray(self.label_layer.data)
            index_slice = None
        else:
            index_slice = x_coord
            label_layer = np.asarray(self.label_layer.data[index_slice])

        updated_label_layer = np.asarray(label_layer).copy()
        current_label_mask = label_layer == point_label
        occupied_by_other_labels = np.logical_and(label_layer != 0, label_layer != point_label)
        if is_positive:
            updated_target_mask = np.logical_or(current_label_mask, prediction)
        else:
            updated_target_mask = np.logical_and(current_label_mask, prediction)

        updated_label_layer[current_label_mask] = 0
        updated_label_layer[np.logical_and(updated_target_mask, ~occupied_by_other_labels)] = point_label

        changed_indices = np.where(updated_label_layer != label_layer)
        index_labels_old = label_layer[changed_indices]
        index_labels_new = updated_label_layer[changed_indices]
        self.label_layer_changes = {
            "indices": changed_indices,
            "old_values": index_labels_old,
            "new_values": index_labels_new,
        }

        with self._suppress_label_paint_undo_hook():
            if self.image_layer.ndim == 2:
                self.label_layer.data = updated_label_layer
            else:
                self.label_layer.data[index_slice] = updated_label_layer
            self.old_points = copy.deepcopy(self.points_layer.data)
            self.label_layer.refresh()

    
    def do_bbox_click(self, coords, bbox_state):
        if bbox_state == BboxState.CLICK:
            if not (self.image_layer.ndim == 2 or self.image_layer.ndim == 3):
                raise RuntimeError("Only 2D and 3D images are supported.")
            self.bbox_first_coords = coords
        elif bbox_state == BboxState.DRAG:
            if self.image_layer.ndim == 2:
                bbox_tmp = np.asarray([self.bbox_first_coords, (self.bbox_first_coords[0], coords[1]), coords, (coords[0], self.bbox_first_coords[1])])
            elif self.image_layer.ndim == 3:
                bbox_tmp = np.asarray([self.bbox_first_coords, (self.bbox_first_coords[0], self.bbox_first_coords[1], coords[2]), coords, (self.bbox_first_coords[0], coords[1], self.bbox_first_coords[2])])
            else:
                raise RuntimeError("Only 2D and 3D images are supported.")
            bbox_tmp = np.rint(bbox_tmp).astype(np.int32)
            self.update_bbox_layer(self.bboxes, bbox_tmp=bbox_tmp)
        else:
            self._save_history()
            if self.image_layer.ndim == 2:
                x_coord = slice(None, None)
                bbox_final = np.asarray([self.bbox_first_coords, (self.bbox_first_coords[0], coords[1]), coords, (coords[0], self.bbox_first_coords[1])])
            elif self.image_layer.ndim == 3:
                x_coord = self.bbox_first_coords[0]
                bbox_final = np.asarray([self.bbox_first_coords, (self.bbox_first_coords[0], self.bbox_first_coords[1], coords[2]), coords, (self.bbox_first_coords[0], coords[1], self.bbox_first_coords[2])])
            else:
                raise RuntimeError("Only 2D and 3D images are supported.")

            new_label = self.label_layer.selected_label
            if self.check_auto_inc_bbox.isChecked():
                new_label = np.max(self.label_layer.data) + 1
                self.label_layer.selected_label = new_label

            bbox_final = np.rint(bbox_final).astype(np.int32)
            self.bboxes[new_label].append(bbox_final)
            self.update_bbox_layer(self.bboxes)

            prediction = self.predict_UniSPAC(points=None, labels=None, bbox=copy.deepcopy(bbox_final), x_coord=x_coord)

            label_layer = np.asarray(self.label_layer.data)
            changed_indices = np.where(prediction == 1)
            index_labels_old = label_layer[changed_indices]
            # label_layer[x_coord][label_layer[x_coord] == point_label] = 0
            label_layer[(prediction == 1) & (label_layer == 0)] = new_label
            index_labels_new = label_layer[changed_indices]
            self.label_layer_changes = {"indices": changed_indices, "old_values": index_labels_old, "new_values": index_labels_new}
            with self._suppress_label_paint_undo_hook():
                self.label_layer.data = label_layer
                self.old_points = copy.deepcopy(self.points_layer.data)
                # self.label_layer.refresh()
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    self.label_layer._save_history(
                        (
                            self.label_layer_changes["indices"],
                            self.label_layer_changes["old_values"],
                            self.label_layer_changes["new_values"],
                        )
                    )

            if self.check_auto_inc_bbox.isChecked():
                # Update the label here too. This way the label stays incremented when switching to click mode
                new_label = np.max(self.label_layer.data) + 1
                self.label_layer.selected_label = new_label


    def generate_gaussian_matrix(self, points_pos, points_lab, h, w, theta=10):
        if points_pos is None or len(points_pos) == 0:
            return np.ones((h, w), dtype=np.float32)

        total_matrix = np.zeros((h, w), dtype=np.float32)
        seen = set()
        inv_two_theta = 0.5 / float(theta)
        # Local patches only: at radius r the Gaussian is negligible vs peak (theta-scale).
        r = int(max(48.0, min(h, w, 8.0 * np.sqrt(float(theta)))))

        for n, (x, y) in enumerate(points_pos):
            key = (int(x), int(y))
            if key in seen:
                continue
            seen.add(key)
            xf, yf = float(x), float(y)
            y0 = max(0, int(np.floor(yf)) - r)
            y1 = min(h, int(np.ceil(yf)) + r + 1)
            x0 = max(0, int(np.floor(xf)) - r)
            x1 = min(w, int(np.ceil(xf)) + r + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            ys = np.arange(y0, y1, dtype=np.float32)
            xs = np.arange(x0, x1, dtype=np.float32)
            yg, xg = np.meshgrid(ys, xs, indexing="ij")
            g = np.exp(-(((xg - xf) ** 2 + (yg - yf) ** 2) * inv_two_theta))
            peak = float(np.max(g))
            if peak > 0.0:
                g *= 1.0 / peak
            total_matrix[y0:y1, x0:x1] += g * (int(points_lab[n]) * 2 - 1)

        if points_lab is not None and len(points_lab) and int(np.max(points_lab)) == 0:
            total_matrix = total_matrix * 2 + 1
        return total_matrix.astype(np.float32, copy=False)

    def _get_prompt_points_for_label(self, point_label, x_coord=None):
        prompt_entries = self.points.get(point_label, [])
        positive_points = []
        negative_points = []

        for coords, is_positive in prompt_entries:
            if self.image_layer.ndim == 2:
                point_xy = [int(coords[1]), int(coords[0])]
            else:
                if int(coords[0]) != int(x_coord):
                    continue
                point_xy = [int(coords[2]), int(coords[1])]
            if is_positive:
                positive_points.append(point_xy)
            else:
                negative_points.append(point_xy)
        return positive_points, negative_points

    def _prompt_anchor_from_existing_mask(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return None
        dist = distance_transform_edt(mask)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        return [int(x), int(y)]

    def _points_to_padded_prompt_space(self, points_xy):
        return [[int(x) + 16, int(y) + 16] for x, y in points_xy]

    def _keep_prompt_connected_component(self, pred_mask, points_xy, neighborhood_radius=3):
        pred_mask = np.asarray(pred_mask, dtype=bool)
        if pred_mask.sum() == 0 or len(points_xy) == 0:
            return pred_mask

        labeled = label_cca(pred_mask.astype(np.uint8), connectivity=1)
        if int(np.max(labeled)) <= 1:
            return pred_mask

        h, w = pred_mask.shape
        keep_ids = set()
        for x, y in np.asarray(points_xy, dtype=np.int32):
            x = int(np.clip(x, 0, w - 1))
            y = int(np.clip(y, 0, h - 1))
            x0 = max(0, x - neighborhood_radius)
            x1 = min(w, x + neighborhood_radius + 1)
            y0 = max(0, y - neighborhood_radius)
            y1 = min(h, y + neighborhood_radius + 1)
            local_ids = np.unique(labeled[y0:y1, x0:x1])
            keep_ids.update(int(v) for v in local_ids if int(v) > 0)

        if keep_ids:
            return np.isin(labeled, list(keep_ids))

        fg_yx = np.column_stack(np.where(pred_mask))
        prompt_yx = np.asarray(points_xy, dtype=np.int32)[:, [1, 0]]
        sq_dists = ((fg_yx[:, None, :] - prompt_yx[None, :, :]) ** 2).sum(axis=2)
        nearest_fg_idx = int(np.argmin(sq_dists.min(axis=1)))
        nearest_y, nearest_x = fg_yx[nearest_fg_idx]
        nearest_component = int(labeled[nearest_y, nearest_x])
        return labeled == nearest_component

    def _autocast_context(self):
        if self.device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _should_tile_xy(self, height, width, tile_size):
        tile_size = int(max(1, tile_size))
        return int(height) > tile_size or int(width) > tile_size

    def _tile_starts(self, size, tile_size, overlap):
        size = int(size)
        tile_size = min(int(max(1, tile_size)), size)
        if tile_size >= size:
            return [0]
        step = max(1, tile_size - int(max(0, overlap)))
        starts = list(range(0, size - tile_size + 1, step))
        last_start = size - tile_size
        if starts[-1] != last_start:
            starts.append(last_start)
        return starts

    def _tile_transfer_slices(self, start, size, full_size, overlap, is_first, is_last):
        end = min(int(start) + int(size), int(full_size))
        actual_size = end - int(start)
        trim_left = 0 if is_first else int(max(0, overlap)) // 2
        trim_right = 0 if is_last else int(max(0, overlap)) - int(max(0, overlap)) // 2
        trim_left = min(trim_left, actual_size)
        trim_right = min(trim_right, max(0, actual_size - trim_left))
        local_start = trim_left
        local_end = actual_size - trim_right
        write_start = int(start) + local_start
        write_end = int(start) + local_end
        return slice(int(start), end), slice(write_start, write_end), slice(local_start, local_end)

    def _predict_mask_tiled_2d(self, raw_slice, point_map):
        h, w = raw_slice.shape[-2:]
        output = torch.zeros((1, 1, h, w), dtype=torch.float32, device="cpu")
        y_starts = self._tile_starts(h, self.inference_tile_size_2d, self.inference_tile_overlap_2d)
        x_starts = self._tile_starts(w, self.inference_tile_size_2d, self.inference_tile_overlap_2d)
        use_teacher_lsd = getattr(self.UniSPAC2D_model, "use_teacher_lsd", True)

        for y_idx, y0 in enumerate(y_starts):
            raw_y, write_y, local_y = self._tile_transfer_slices(
                y0,
                self.inference_tile_size_2d,
                h,
                self.inference_tile_overlap_2d,
                is_first=y_idx == 0,
                is_last=y_idx == len(y_starts) - 1,
            )
            for x_idx, x0 in enumerate(x_starts):
                raw_x, write_x, local_x = self._tile_transfer_slices(
                    x0,
                    self.inference_tile_size_2d,
                    w,
                    self.inference_tile_overlap_2d,
                    is_first=x_idx == 0,
                    is_last=x_idx == len(x_starts) - 1,
                )
                raw_tile = raw_slice[:, :, raw_y, raw_x].to(self.device)
                point_tile = point_map[:, :, raw_y, raw_x].to(self.device)
                with torch.inference_mode(), self._autocast_context():
                    mask_prob, _teacher = self.UniSPAC2D_model.predict_mask_with_teacher(
                        raw_tile,
                        point_tile,
                        teacher=None,
                        use_teacher_lsd=use_teacher_lsd,
                    )
                output[:, :, write_y, write_x] = mask_prob.float().detach().cpu()[:, :, local_y, local_x]
        return output

    def _predict_affinity_tiled_2d(self, raw_slice):
        h, w = raw_slice.shape[-2:]
        output = torch.zeros((1, 2, h, w), dtype=torch.float32, device="cpu")
        y_starts = self._tile_starts(h, self.inference_tile_size_2d, self.inference_tile_overlap_2d)
        x_starts = self._tile_starts(w, self.inference_tile_size_2d, self.inference_tile_overlap_2d)

        for y_idx, y0 in enumerate(y_starts):
            raw_y, write_y, local_y = self._tile_transfer_slices(
                y0,
                self.inference_tile_size_2d,
                h,
                self.inference_tile_overlap_2d,
                is_first=y_idx == 0,
                is_last=y_idx == len(y_starts) - 1,
            )
            for x_idx, x0 in enumerate(x_starts):
                raw_x, write_x, local_x = self._tile_transfer_slices(
                    x0,
                    self.inference_tile_size_2d,
                    w,
                    self.inference_tile_overlap_2d,
                    is_first=x_idx == 0,
                    is_last=x_idx == len(x_starts) - 1,
                )
                raw_tile = raw_slice[:, :, raw_y, raw_x].to(self.device)
                with torch.inference_mode(), self._autocast_context():
                    teacher = self.UniSPAC2D_model.predict_teacher_outputs(
                        raw_tile,
                        use_teacher_lsd=True,
                    )
                output[:, :, write_y, write_x] = teacher["affinity_prob"].float().detach().cpu()[:, :, local_y, local_x]
        return output

    def _predict_mask_tiled_3d(self, raw_patch, pre_mask2d_slice0):
        h, w = raw_patch.shape[2], raw_patch.shape[3]
        output = torch.zeros((1, 1, h, w, raw_patch.shape[-1]), dtype=torch.float32, device="cpu")
        y_starts = self._tile_starts(h, self.inference_tile_size_3d, self.inference_tile_overlap_3d)
        x_starts = self._tile_starts(w, self.inference_tile_size_3d, self.inference_tile_overlap_3d)

        for y_idx, y0 in enumerate(y_starts):
            raw_y, write_y, local_y = self._tile_transfer_slices(
                y0,
                self.inference_tile_size_3d,
                h,
                self.inference_tile_overlap_3d,
                is_first=y_idx == 0,
                is_last=y_idx == len(y_starts) - 1,
            )
            for x_idx, x0 in enumerate(x_starts):
                raw_x, write_x, local_x = self._tile_transfer_slices(
                    x0,
                    self.inference_tile_size_3d,
                    w,
                    self.inference_tile_overlap_3d,
                    is_first=x_idx == 0,
                    is_last=x_idx == len(x_starts) - 1,
                )
                raw_tile = raw_patch[:, :, raw_y, raw_x, :].to(self.device)
                seed_tile = pre_mask2d_slice0[:, raw_y, raw_x].to(self.device)
                with torch.inference_mode(), self._autocast_context():
                    y_mask, _y_affinity, _y_lsds = self.UniSPAC3D_model(raw_tile, seed_tile)
                output[:, :, write_y, write_x, :] = y_mask.float().detach().cpu()[:, :, local_y, local_x, :]
        return output

    def _get_interactive_teacher_for_slice(self, x_coord=None):
        use_teacher_lsd = getattr(self.UniSPAC2D_model, "use_teacher_lsd", True)
        if self.image_layer.ndim == 2:
            if self._interactive_teacher_cache is None:
                raw_slice = self.raw_tensors.to(self.device)
                with torch.inference_mode(), self._autocast_context():
                    teacher = self.UniSPAC2D_model.predict_teacher_outputs(
                        raw_slice,
                        use_teacher_lsd=use_teacher_lsd,
                    )
                self._interactive_teacher_cache = {"raw_slice": raw_slice, "teacher": teacher}
                self._interactive_teacher_z = None
            return self._interactive_teacher_cache["raw_slice"], self._interactive_teacher_cache["teacher"]

        x_coord = int(x_coord)
        if self._interactive_teacher_cache is None or self._interactive_teacher_z != x_coord:
            raw_slice = self.raw_tensors[:, :, x_coord].to(self.device)
            with torch.inference_mode(), self._autocast_context():
                teacher = self.UniSPAC2D_model.predict_teacher_outputs(
                    raw_slice,
                    use_teacher_lsd=use_teacher_lsd,
                )
            self._interactive_teacher_cache = {"raw_slice": raw_slice, "teacher": teacher}
            self._interactive_teacher_z = x_coord
        return self._interactive_teacher_cache["raw_slice"], self._interactive_teacher_cache["teacher"]

    def predict_UniSPAC(self, points, labels, bbox, x_coord=None, point_label=None):
        if point_label is None:
            return None

        positive_points, negative_points = self._get_prompt_points_for_label(point_label, x_coord=x_coord)
        if self.image_layer.ndim == 2:
            current_label_mask = np.asarray(self.label_layer.data == point_label)
            h0, w0 = self.image_layer.data.shape[0], self.image_layer.data.shape[1]
        elif self.image_layer.ndim == 3:
            current_label_mask = np.asarray(self.label_layer.data[int(x_coord)] == point_label)
            h0, w0 = self.image_layer.data.shape[1], self.image_layer.data.shape[2]
        else:
            raise RuntimeError("Only 2D and 3D images are supported.")

        if len(positive_points) == 0:
            anchor_point = self._prompt_anchor_from_existing_mask(current_label_mask)
            if anchor_point is None:
                show_warning("Add a positive prompt first, or select an existing neuron label before using negative prompts.")
                return None
            positive_points = [anchor_point]

        prompt_points = positive_points + negative_points
        prompt_labels = [1] * len(positive_points) + [0] * len(negative_points)
        padded_prompt_points = self._points_to_padded_prompt_space(prompt_points)
        point_map = self.generate_gaussian_matrix(
            padded_prompt_points,
            prompt_labels,
            self.raw_tensors.shape[-2],
            self.raw_tensors.shape[-1],
            theta=30.0,
        )
        point_map = torch.tensor(point_map, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.point_map = point_map

        if self._should_tile_xy(self.raw_tensors.shape[-2], self.raw_tensors.shape[-1], self.inference_tile_size_2d):
            mask_prob = self._predict_mask_tiled_2d(raw_slice=self.raw_tensors if self.image_layer.ndim == 2 else self.raw_tensors[:, :, int(x_coord)], point_map=self.point_map)
        else:
            raw_slice, teacher = self._get_interactive_teacher_for_slice(x_coord=x_coord)
            with torch.inference_mode(), self._autocast_context():
                mask_prob, _teacher = self.UniSPAC2D_model.predict_mask_with_teacher(
                    raw_slice,
                    self.point_map.to(self.device),
                    teacher=teacher,
                    use_teacher_lsd=getattr(self.UniSPAC2D_model, "use_teacher_lsd", True),
                )
        prediction = mask_prob.float().detach().cpu().numpy()[0, 0] >= 0.5
        prediction = prediction[16 : 16 + h0, 16 : 16 + w0]
        prediction = self._keep_prompt_connected_component(prediction, positive_points)
        return np.asarray(prediction, dtype=bool)
    

    def _merge_trace_slice_with_current_label(self, label_layer, traced_mask, current_label, iou_threshold=0.30):
        label_layer = np.asarray(label_layer).copy()
        traced_mask = np.asarray(traced_mask, dtype=bool)
        if not np.any(traced_mask):
            return label_layer

        overlap_labels = np.unique(label_layer[traced_mask])
        overlap_labels = [int(label) for label in overlap_labels if int(label) not in (0, int(current_label))]
        for overlap_label in overlap_labels:
            overlap_mask = label_layer == overlap_label
            intersection = int(np.logical_and(traced_mask, overlap_mask).sum())
            if intersection == 0:
                continue
            union = int(np.logical_or(traced_mask, overlap_mask).sum())
            if union == 0:
                continue
            if (intersection / float(union)) > float(iou_threshold):
                label_layer[overlap_mask] = int(current_label)
        return label_layer

    def _filter_trace_mask_by_xy_overlap_with_previous(self, mask, prev_mask):
        """Keep only 4-connected components whose XY projection overlaps prev_mask."""
        mask = np.asarray(mask, dtype=bool)
        prev_mask = np.asarray(prev_mask, dtype=bool)
        if not np.any(mask):
            return mask
        if not np.any(prev_mask):
            return np.zeros_like(mask, dtype=bool)

        labeled = label_cca(mask.astype(np.uint8), connectivity=1)
        keep_mask = np.zeros_like(mask, dtype=bool)
        for component_id in range(1, int(np.max(labeled)) + 1):
            component_mask = labeled == component_id
            if np.any(component_mask & prev_mask):
                keep_mask |= component_mask
        return keep_mask

    def trace_neuron(self, direction,trace_slices=8, start_coords=None):
        if not self.is_3d_model_loaded or self.UniSPAC3D_model is None:
            show_warning("3D checkpoint is not loaded. 2D inference is available, but tracing is disabled.")
            return
        if int(self.label_layer.selected_label) == 0:
            show_warning("Tracing requires a non-zero selected neuron label.")
            return
        if self.image_layer.ndim == 3:
            self._save_history()
            if start_coords is not None:
                trace_coords = np.round(np.asarray(start_coords)).astype(np.int64).ravel()
            else:
                trace_coords = np.round(np.asarray(self.viewer.cursor.position)[:3]).astype(np.int64).ravel()
            self._append_click_history(
                "canvas_trace",
                "trace_plus_z" if direction == 1 else "trace_minus_z",
                int(self.label_layer.selected_label),
                trace_coords,
            )
            if start_coords is not None:
                index_slice = int(start_coords[0])
            else:
                index_slice = int(self.viewer.cursor.position[0])
            ##Load image
            if direction == 1:
                raw_patch = self.raw_tensors[:,:,index_slice:(index_slice+trace_slices)]
            elif (index_slice-trace_slices)>0:
                raw_patch = self.raw_tensors[:,:,(index_slice-trace_slices):index_slice]
                raw_patch = torch.flip(raw_patch,dims=[2])
            else:
                raw_patch = self.raw_tensors[:,:,:index_slice+1]
            raw_patch = raw_patch.permute(0,1,3,4,2)
            # print("raw shape = {}".format(raw_patch.shape))
            ##Load 2D mask
            pre_mask2d_slice0 = (self.label_layer.data[index_slice] == self.label_layer.selected_label)
            # pre_mask2d_slice0 = np.pad(pre_mask2d_slice0,((0,raw_patch.shape[2]-pre_mask2d_slice0.shape[0]),(0,raw_patch.shape[3]-pre_mask2d_slice0.shape[1])),'constant',constant_values = (0,0)) 
            pre_mask2d_slice0 = np.pad(pre_mask2d_slice0,((16,self.pad_size_x+16),(16,self.pad_size_y+16)),'constant',constant_values = (0,0)) 
            pre_mask2d_slice0 = torch.tensor(pre_mask2d_slice0 ,dtype=torch.float32).unsqueeze(0)
            # print("pre_mask2d_slice0 shape = {}".format(pre_mask2d_slice0.shape))
            if raw_patch.shape[-1] == trace_slices:
                true_trace_slices = trace_slices
            else:
                true_trace_slices = raw_patch.shape[-1]
                raw_patch = torch.nn.functional.pad(raw_patch, (0,trace_slices-true_trace_slices),mode='constant',value=0) ##pad last dim

            if self._should_tile_xy(raw_patch.shape[2], raw_patch.shape[3], self.inference_tile_size_3d):
                y_mask = self._predict_mask_tiled_3d(raw_patch, pre_mask2d_slice0)
            else:
                with torch.inference_mode(), self._autocast_context():
                    y_mask,_,_ = self.UniSPAC3D_model(raw_patch.to(self.device), pre_mask2d_slice0.to(self.device))

            y_mask = (y_mask>0.5)+0
            y_mask = y_mask.squeeze().detach().cpu().numpy().transpose(2,0,1) #zxy
            # y_mask = y_mask[:,:self.image_layer.data.shape[1],:self.image_layer.data.shape[2]]
            y_mask = y_mask[:,16:16+self.image_layer.data.shape[1],16:16+self.image_layer.data.shape[2]]

            #Render
            # print("index_slice={},true_trace_slices={}".format(index_slice,true_trace_slices))
            prev_trace_mask = np.asarray(y_mask[0] == 1, dtype=bool)
            with self._suppress_label_paint_undo_hook():
                for index_add in range(1,true_trace_slices):
                    traced_slice_mask = np.asarray(y_mask[index_add] == 1, dtype=bool)
                    traced_slice_mask = self._filter_trace_mask_by_xy_overlap_with_previous(
                        traced_slice_mask,
                        prev_trace_mask,
                    )
                    prev_trace_mask = traced_slice_mask
                    if direction == 1:
                        target_index = index_slice + index_add
                    else:
                        target_index = index_slice - index_add

                    label_layer = np.asarray(self.label_layer.data[target_index]).copy()
                    label_layer = self._merge_trace_slice_with_current_label(
                        label_layer,
                        traced_slice_mask,
                        self.label_layer.selected_label,
                        iou_threshold=0.30,
                    )
                    current_label_mask = label_layer == self.label_layer.selected_label
                    updated_target_mask = np.logical_or(current_label_mask, traced_slice_mask)
                    label_layer[current_label_mask] = 0
                    label_layer[updated_target_mask] = self.label_layer.selected_label
                    self.label_layer.data[target_index] = label_layer

            self.label_layer.refresh()
        

    def _make_everything_progress_callback(self, title, maximum):
        progress = QProgressDialog("", "Cancel", 0, maximum, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(True)
        progress.setValue(0)
        start_time = time.monotonic()

        def _update(value, label_text):
            if value is None:
                progress.setRange(0, 0)
                progress.setLabelText(
                    self._label_with_runtime_status(label_text, start_time=start_time)
                )
            else:
                if progress.minimum() == 0 and progress.maximum() == 0:
                    progress.setRange(0, maximum)
                progress.setValue(int(value))
                progress.setLabelText(
                    self._label_with_runtime_status(
                        label_text,
                        start_time=start_time,
                        value=int(value),
                        total=int(maximum),
                    )
                )
            QApplication.processEvents()
            if progress.wasCanceled():
                raise RuntimeError(f"{title} cancelled.")

        return progress, _update

    def _read_memory_usage_text(self):
        try:
            rss_kib = 0
            with open("/proc/self/status", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        rss_kib = int(line.split()[1])
                        break

            meminfo = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    key, value = line.split(":", 1)
                    meminfo[key] = int(value.strip().split()[0])

            total_kib = meminfo.get("MemTotal", 0)
            available_kib = meminfo.get("MemAvailable", 0)
            if rss_kib <= 0 or total_kib <= 0 or available_kib <= 0:
                return None

            used_kib = total_kib - available_kib
            kib_per_gib = 1024.0 * 1024.0
            proc_gib = rss_kib / kib_per_gib
            total_gib = total_kib / kib_per_gib
            used_gib = used_kib / kib_per_gib
            proc_pct = 100.0 * float(rss_kib) / float(total_kib)
            used_pct = 100.0 * float(used_kib) / float(total_kib)
            return (
                f"Process RAM: {proc_gib:.2f} GiB ({proc_pct:.1f}% of system)\n"
                f"System RAM: {used_gib:.2f}/{total_gib:.2f} GiB ({used_pct:.1f}%)"
            )
        except (OSError, ValueError, IndexError):
            return None

    def _label_with_memory_usage(self, label_text):
        memory_text = self._read_memory_usage_text()
        if not memory_text:
            return label_text
        return f"{label_text}\n{memory_text}"

    def _format_duration(self, seconds):
        seconds = max(0, int(seconds))
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours:d}h {minutes:02d}m {secs:02d}s"
        if minutes:
            return f"{minutes:d}m {secs:02d}s"
        return f"{secs:d}s"

    def _label_with_runtime_status(self, label_text, *, start_time=None, value=None, total=None):
        lines = [str(label_text)]
        if start_time is not None:
            elapsed = time.monotonic() - float(start_time)
            timing = f"Elapsed: {self._format_duration(elapsed)}"
            if value is not None and total is not None and int(value) > 0:
                total = max(int(total), 1)
                fraction = min(max(float(value) / float(total), 1e-6), 1.0)
                remaining = elapsed * (1.0 - fraction) / fraction
                timing += f" | ETA: {self._format_duration(remaining)}"
            else:
                timing += " | ETA: estimating..."
            lines.append(timing)
        memory_text = self._read_memory_usage_text()
        if memory_text:
            lines.append(memory_text)
        return "\n".join(lines)

    def _compute_everything_affinity_for_tensor(self, raw_slice, h0, w0):
        if self._should_tile_xy(raw_slice.shape[-2], raw_slice.shape[-1], self.inference_tile_size_2d):
            y_affinity = self._predict_affinity_tiled_2d(raw_slice)
        else:
            with torch.inference_mode(), self._autocast_context():
                teacher = self.UniSPAC2D_model.predict_teacher_outputs(
                    raw_slice.to(self.device),
                    use_teacher_lsd=True,
                )
            y_affinity = teacher["affinity_prob"].float().detach().cpu()
        aff = y_affinity.numpy()
        if aff.ndim == 4:
            aff = aff[0]
        aff_crop = aff[:, 16 : 16 + h0, 16 : 16 + w0]
        return np.ascontiguousarray(aff_crop.astype(np.float32, copy=True))

    def _everything_3d_affinity_tile_count(self):
        h, w = int(self.raw_tensors.shape[-2]), int(self.raw_tensors.shape[-1])
        z = int(self.raw_tensors.shape[2])
        if (
            not self._should_tile_xy(h, w, self.inference_tile_size_3d)
            and z <= int(self.inference_tile_depth_3d)
        ):
            return 1
        y_starts = self._tile_starts(h, self.inference_tile_size_3d, self.inference_tile_overlap_3d)
        x_starts = self._tile_starts(w, self.inference_tile_size_3d, self.inference_tile_overlap_3d)
        z_starts = self._tile_starts(z, self.inference_tile_depth_3d, self.inference_tile_depth_overlap_3d)
        return max(1, len(y_starts) * len(x_starts) * len(z_starts))

    def _prepare_everything_raw_volume_3d(self):
        z_dim, h0, w0 = self.image_layer.data.shape
        raw_volume = self.raw_tensors.permute(0, 1, 3, 4, 2)
        z_pad = int(raw_volume.shape[-1] % 2)
        if z_pad:
            raw_volume = torch.nn.functional.pad(raw_volume, (0, 1), mode="constant", value=0)
        return raw_volume, z_dim, h0, w0

    def _finalize_everything_affinity_volume_3d(self, y_affinity, z_dim, h0, w0):
        y_affinity = y_affinity[..., :z_dim]
        aff = y_affinity.numpy()
        if aff.ndim == 5:
            aff = aff[0]
        aff = aff[:, 16 : 16 + h0, 16 : 16 + w0, :z_dim]
        aff = np.transpose(aff, (0, 3, 1, 2))
        # Model channels follow raw tensor axes (y, x, z); waterz expects z, y, x.
        aff = aff[[2, 0, 1], :, :, :]
        return np.ascontiguousarray(aff.astype(np.float32, copy=True))

    def _predict_affinity_tiled_3d(self, raw_volume, progress_cb=None, progress_offset=0):
        h, w, z = raw_volume.shape[2], raw_volume.shape[3], raw_volume.shape[4]
        output = torch.zeros((1, 3, h, w, z), dtype=torch.float32, device="cpu")
        y_starts = self._tile_starts(h, self.inference_tile_size_3d, self.inference_tile_overlap_3d)
        x_starts = self._tile_starts(w, self.inference_tile_size_3d, self.inference_tile_overlap_3d)
        z_starts = self._tile_starts(z, self.inference_tile_depth_3d, self.inference_tile_depth_overlap_3d)
        total_tiles = max(1, len(y_starts) * len(x_starts) * len(z_starts))

        tile_idx = 0
        for z_idx, z0 in enumerate(z_starts):
            raw_z, write_z, local_z = self._tile_transfer_slices(
                z0,
                self.inference_tile_depth_3d,
                z,
                self.inference_tile_depth_overlap_3d,
                is_first=z_idx == 0,
                is_last=z_idx == len(z_starts) - 1,
            )
            for y_idx, y0 in enumerate(y_starts):
                raw_y, write_y, local_y = self._tile_transfer_slices(
                    y0,
                    self.inference_tile_size_3d,
                    h,
                    self.inference_tile_overlap_3d,
                    is_first=y_idx == 0,
                    is_last=y_idx == len(y_starts) - 1,
                )
                for x_idx, x0 in enumerate(x_starts):
                    tile_idx += 1
                    if progress_cb is not None:
                        progress_cb(
                            progress_offset + tile_idx - 1,
                            f"Everything-3D: predicting affinity tile {tile_idx}/{total_tiles}",
                        )
                    raw_x, write_x, local_x = self._tile_transfer_slices(
                        x0,
                        self.inference_tile_size_3d,
                        w,
                        self.inference_tile_overlap_3d,
                        is_first=x_idx == 0,
                        is_last=x_idx == len(x_starts) - 1,
                    )
                    raw_tile = raw_volume[:, :, raw_y, raw_x, raw_z].to(self.device)
                    with torch.inference_mode(), self._autocast_context():
                        teacher = self.UniSPAC3D_model._teacher_forward(raw_tile)
                    tile_affinity = teacher["affinity_prob"].float().detach().cpu()
                    output[:, :, write_y, write_x, write_z] = tile_affinity[
                        :, :, local_y, local_x, local_z
                    ]
                    del raw_tile, teacher, tile_affinity
                    if torch.cuda.is_available() and self.device == "cuda":
                        torch.cuda.empty_cache()
        return output

    def _compute_everything_affinity_volume_3d(self, progress_cb=None):
        raw_volume, z_dim, h0, w0 = self._prepare_everything_raw_volume_3d()

        should_tile_3d = (
            self._should_tile_xy(raw_volume.shape[2], raw_volume.shape[3], self.inference_tile_size_3d)
            or int(raw_volume.shape[4]) > int(self.inference_tile_depth_3d)
        )
        if should_tile_3d:
            y_affinity = self._predict_affinity_tiled_3d(raw_volume, progress_cb=progress_cb)
            return self._finalize_everything_affinity_volume_3d(y_affinity, z_dim, h0, w0)

        with torch.inference_mode(), self._autocast_context():
            teacher = self.UniSPAC3D_model._teacher_forward(raw_volume.to(self.device))
        y_affinity = teacher["affinity_prob"].float().detach().cpu()
        return self._finalize_everything_affinity_volume_3d(y_affinity, z_dim, h0, w0)

    def _dilate_everything_instance_masks(self, labels, iterations=2, progress=None, title="Everything-3D"):
        """Per-instance binary dilation (not whole-foreground); overlaps use last-writer order."""
        labels = np.asarray(labels)
        if labels.ndim not in (2, 3):
            return labels

        if progress is not None:
            dilation_start = time.monotonic()
            progress.setRange(0, 0)
            progress.setLabelText(
                self._label_with_runtime_status(
                    f"{title}: collecting labels for dilation",
                    start_time=dilation_start,
                )
            )
            QApplication.processEvents()
            if progress.wasCanceled():
                raise RuntimeError(f"{title} cancelled.")
        else:
            dilation_start = None

        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels != 0]
        total_labels = int(unique_labels.size)
        if total_labels == 0:
            return np.zeros_like(labels, dtype=labels.dtype)

        if progress is not None:
            progress.setRange(0, total_labels)
            progress.setValue(0)

        out = np.zeros_like(labels, dtype=labels.dtype)
        for idx, uid in enumerate(unique_labels, start=1):
            mask = labels == uid
            mask_dilated = binary_dilation(mask, iterations=iterations)
            out[mask_dilated] = uid
            if progress is not None:
                progress.setValue(idx)
                progress.setLabelText(
                    self._label_with_runtime_status(
                        f"{title}: dilating mask {idx}/{total_labels} (label={int(uid)})",
                        start_time=dilation_start,
                        value=idx,
                        total=total_labels,
                    )
                )
                QApplication.processEvents()
                if progress.wasCanceled():
                    raise RuntimeError(f"{title} cancelled.")
        return out

    def _segment_everything_from_affinity(self, affinity_crop):
        seg_kw = self._affinity_seg_kwargs_from_ui()
        return segmentation_from_predicted_affinity(affinity_crop, **seg_kw)

    def _segment_everything_volume_from_affinity_with_memory_progress(
        self,
        affinity_volume,
        progress,
        *,
        progress_offset=0,
        progress_steps=4,
        progress_maximum=1,
    ):
        seg_kw = self._affinity_seg_kwargs_from_ui()
        state_lock = threading.Lock()
        state = {
            "step": 0,
            "total": max(int(progress_steps), 1),
            "message": "Everything-3D: preparing watershed",
        }
        result = {"value": None, "error": None}

        def _worker_progress(step, total, message):
            with state_lock:
                state["step"] = int(step)
                state["total"] = max(int(total), 1)
                state["message"] = str(message)

        def _worker():
            try:
                result["value"] = segmentation_from_predicted_affinity_volume(
                    affinity_volume,
                    progress_callback=_worker_progress,
                    **seg_kw,
                )
            except BaseException as exc:
                result["error"] = exc

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        segmentation_start = time.monotonic()

        while worker.is_alive():
            with state_lock:
                step = int(state["step"])
                total = max(int(state["total"]), 1)
                message = str(state["message"])

            lower_message = message.lower()
            is_blocked_waterz = (
                "running waterz agglomeration" in lower_message
                or "rebuilding waterz cache" in lower_message
            )
            mapped = int(progress_offset + (float(step) / float(total)) * int(progress_steps))
            if is_blocked_waterz:
                progress.setRange(0, 0)
            else:
                if progress.minimum() == 0 and progress.maximum() == 0:
                    progress.setRange(0, progress_maximum)
                progress.setValue(mapped)

            progress.setLabelText(
                self._label_with_runtime_status(
                    message,
                    start_time=segmentation_start,
                    value=mapped,
                    total=progress_maximum,
                )
            )
            QApplication.processEvents()
            QtCore.QThread.msleep(500)

        worker.join()
        if progress.minimum() == 0 and progress.maximum() == 0:
            progress.setRange(0, progress_maximum)
        if result["error"] is not None:
            raise result["error"]
        return result["value"]

    def _predict_everything_3d(self, force_new_affinity=False):
        self._validate_everything_3d_input()
        need_affinity = force_new_affinity or self._everything_aff_volume is None
        affinity_steps = self._everything_3d_affinity_tile_count() if need_affinity else 0
        segmentation_steps = 4
        total_steps = max(1, affinity_steps + segmentation_steps + 1)
        progress, progress_cb = self._make_everything_progress_callback(
            "Running Everything-3D",
            total_steps,
        )

        try:
            if need_affinity:
                progress_cb(0, "Everything-3D: predicting 3D affinities")
                self._everything_aff_volume = self._compute_everything_affinity_volume_3d(
                    progress_cb=progress_cb
                )

            progress_cb(affinity_steps, "Everything-3D: watershed/waterz segmentation")
            prediction = self._segment_everything_volume_from_affinity_with_memory_progress(
                self._everything_aff_volume,
                progress,
                progress_offset=affinity_steps,
                progress_steps=segmentation_steps,
                progress_maximum=total_steps,
            ).astype(np.int64, copy=False)
            progress_cb(affinity_steps + segmentation_steps, "Everything-3D: dilating masks")
            prediction = self._dilate_everything_instance_masks(
                prediction,
                progress=progress,
                title="Everything-3D",
            )
            progress_cb(total_steps, "Everything-3D: done")
            return prediction
        finally:
            progress.close()

    def _validate_everything_3d_input(self):
        if self.image_layer is None or self.image_layer.ndim != 3:
            raise RuntimeError("Everything-3D requires a 3D image volume.")
        if getattr(self.image_layer, "rgb", False):
            raise RuntimeError("Everything-3D only supports grayscale 3D volumes, not RGB images.")
        if not self.chk_enable_everything3d.isChecked():
            raise RuntimeError("Everything-3D is disabled.")
        if not self.is_3d_model_loaded or self.UniSPAC3D_model is None:
            raise RuntimeError("Everything-3D requires a loaded 3D checkpoint.")

    def predict_everything(self, force_new_affinity=False):
        if self.image_layer.ndim == 2:
            point_map = torch.ones(self.raw_tensors.shape[-2:], dtype=torch.float32).unsqueeze(0)
            self.point_map = point_map

            run_forward = force_new_affinity or self._everything_aff_crop is None
            if run_forward:
                h0, w0 = self.image_layer.data.shape[0], self.image_layer.data.shape[1]
                self._everything_aff_crop = self._compute_everything_affinity_for_tensor(
                    self.raw_tensors,
                    h0,
                    w0,
                )
                self._everything_aff_z = None

            return self._dilate_everything_instance_masks(
                self._segment_everything_from_affinity(self._everything_aff_crop)
            )

        if self._is_everything_3d_enabled():
            return self._predict_everything_3d(force_new_affinity=force_new_affinity)

        if self._is_grayscale_3d_volume():
            point_map = torch.ones(self.raw_tensors.shape[-2:], dtype=torch.float32).unsqueeze(0)
            self.point_map = point_map

            run_forward = force_new_affinity or self._everything_aff_crop is None
            z_cur = int(self.viewer.cursor.position[0])
            if not run_forward and self._everything_aff_z != z_cur:
                run_forward = True

            if run_forward:
                raw_slice = self.raw_tensors[:, :, z_cur]
                h0, w0 = self.image_layer.data.shape[1], self.image_layer.data.shape[2]
                self._everything_aff_crop = self._compute_everything_affinity_for_tensor(
                    raw_slice,
                    h0,
                    w0,
                )
                self._everything_aff_z = z_cur

            return self._dilate_everything_instance_masks(
                self._segment_everything_from_affinity(self._everything_aff_crop)
            )

        raise RuntimeError("Only 2D and 3D images are supported.")

    def update_points_layer(self, points):
        self.point_size = int(self.le_point_size.text())
        selected_layer = None
        if self.viewer.layers.selection.active != self.points_layer:
            selected_layer = self.viewer.layers.selection.active
        if self.points_layer is not None and self.points_layer in self.viewer.layers:
            self.viewer.layers.remove(self.points_layer)

        points_flattened = []
        colors_flattended = []
        if points is not None:
            for label, label_points in points.items():
                points_flattened.extend([item[0] for item in label_points])
                color = self._get_or_create_label_color(label)
                colors = [color] * len(label_points)
                colors_flattended.extend(colors)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            add_points_kwargs = {
                "name": self.points_layer_name,
                "data": np.asarray(points_flattened),
                "face_color": colors_flattended,
                "size": self.point_size,
            }
            if "border_color" in inspect.signature(self.viewer.add_points).parameters:
                add_points_kwargs["border_color"] = "white"
            else:
                add_points_kwargs["edge_color"] = "white"
            self.points_layer = self.viewer.add_points(**add_points_kwargs)
        self.points_layer.editable = False

        if selected_layer is not None:
            self.viewer.layers.selection.active = selected_layer
        self.points_layer.refresh()

    def _clear_current_slice_prompts(self):
        if not self.is_active or self.label_layer is None:
            show_warning("Activate UniSPAC first before clearing prompts.")
            return

        selected_label = int(self.label_layer.selected_label)
        if selected_label <= 0:
            show_warning("Select a non-zero label before clearing prompts.")
            return

        prompt_entries = self.points.get(selected_label)
        if not prompt_entries:
            show_warning("No prompts found for the current label.")
            return

        if self.image_layer.ndim == 2:
            kept_entries = []
        elif self.image_layer.ndim == 3:
            current_slice = int(self.viewer.dims.current_step[0])
            kept_entries = [
                (coords, is_positive)
                for coords, is_positive in prompt_entries
                if int(coords[0]) != current_slice
            ]
        else:
            raise RuntimeError("Only 2D and 3D images are supported.")

        if len(kept_entries) == len(prompt_entries):
            show_warning("No prompts found on the current 2D slice for the selected label.")
            return

        self._save_history()
        if kept_entries:
            self.points[selected_label] = kept_entries
        else:
            del self.points[selected_label]
            if self.point_label == selected_label:
                self.point_label = None

        self._append_click_history(
            "button",
            "clear_slice_prompts",
            neuron_label=selected_label,
            detail="ndim={}".format(self.image_layer.ndim),
        )
        self.update_points_layer(self.points)
        if self.points_layer is not None:
            self.old_points = copy.deepcopy(self.points_layer.data)

    def update_bbox_layer(self, bboxes, bbox_tmp=None):
        self.bbox_edge_width = int(self.le_bbox_edge_width.text())
        bboxes_flattened = []
        edge_colors = []
        for _, bbox in bboxes.items():
            bboxes_flattened.extend(bbox)
            edge_colors.extend(['skyblue'] * len(bbox))
        if bbox_tmp is not None:
            bboxes_flattened.append(bbox_tmp)
            edge_colors.append('steelblue')
        self.bbox_layer.data = bboxes_flattened
        self.bbox_layer.edge_width = [self.bbox_edge_width] * len(bboxes_flattened)
        self.bbox_layer.edge_color = edge_colors
        self.bbox_layer.face_color = [(0, 0, 0, 0)] * len(bboxes_flattened)

    def find_changed_point(self, old_points, new_points):
        if len(new_points) == 0:
            old_point = old_points
        else:
            old_point = np.array([x for x in old_points if not np.any((x == new_points).all(1))])
        if len(old_points) == 0:
            new_point = new_points
        else:
            new_point = np.array([x for x in new_points if not np.any((x == old_points).all(1))])

        if len(old_point) == 0:
            deleted_point = None
        else:
            deleted_point = old_point[0]

        if len(new_point) == 0:
            new_point = None
        else:
            new_point = new_point[0]

        return deleted_point, new_point

    def find_point_label(self, point):
        for label, label_points in self.points.items():
            if np.in1d(point, label_points).all(axis=0):
                return label
        raise RuntimeError("Could not identify label.")

    def remove_all_widget_callbacks(self, layer):
        callback_types = ['mouse_double_click_callbacks', 'mouse_drag_callbacks', 'mouse_move_callbacks',
                          'mouse_wheel_callbacks', 'keymap']
        for callback_type in callback_types:
            callbacks = getattr(layer, callback_type)
            if isinstance(callbacks, list):
                for callback in list(callbacks):
                    if inspect.ismethod(callback) and callback.__self__ == self:
                        callbacks.remove(callback)
            elif isinstance(callbacks, dict):
                for key in list(callbacks.keys()):
                    if inspect.ismethod(callbacks[key]) and callbacks[key].__self__ == self:
                        del callbacks[key]
            else:
                raise RuntimeError("Could not determine callbacks type.")

    def find_corners(self, coords):
        # convert the coordinates to numpy arrays
        coords = np.array(coords)

        # find the indices of the leftmost, rightmost, topmost, and bottommost coordinates
        left_idx = np.min(coords[:, 0])
        right_idx = np.max(coords[:, 0])
        top_idx = np.min(coords[:, 1])
        bottom_idx = np.max(coords[:, 1])

        # determine the top left and bottom right coordinates
        # top_left_coord = coords[top_idx, :] if left_idx != top_idx else coords[right_idx, :]
        # bottom_right_coord = coords[bottom_idx, :] if right_idx != bottom_idx else coords[left_idx, :]

        top_left_coord = [left_idx, top_idx]
        bottom_right_coord = [right_idx, bottom_idx]

        return top_left_coord, bottom_right_coord

    def _reset_history(self, event=None):
        self._undo_history = deque(maxlen=MAX_UNDO_STEPS)
        self._redo_history = deque(maxlen=MAX_UNDO_STEPS)
        self._sync_label_data_undo_cache()

        self._update_undo_button_state()

    @contextmanager
    def _suppress_label_paint_undo_hook(self, label_layer=None):
        prev = getattr(self, "_suppress_widget_label_undo_hooks", False)
        self._suppress_widget_label_undo_hooks = True
        try:
            yield
        finally:
            self._suppress_widget_label_undo_hooks = prev
            self._sync_label_data_undo_cache(label_layer)

    def _connect_label_paint_undo_hook(self):
        hook_layers = getattr(self, "_label_paint_hook_layers", None)
        if hook_layers is None:
            hook_layers = {}
            self._label_paint_hook_layers = hook_layers
        data_hook_layers = getattr(self, "_label_data_hook_layers", None)
        if data_hook_layers is None:
            data_hook_layers = {}
            self._label_data_hook_layers = data_hook_layers

        live_label_layers = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, self.layer_types["labels"])
        ]

        for hooked_layer in list(hook_layers.keys()):
            if hooked_layer not in live_label_layers:
                try:
                    hooked_layer.events.paint.disconnect(hook_layers[hooked_layer])
                except (ValueError, KeyError, RuntimeError):
                    pass
                del hook_layers[hooked_layer]
        for hooked_layer in list(data_hook_layers.keys()):
            if hooked_layer not in live_label_layers:
                try:
                    hooked_layer.events.data.disconnect(data_hook_layers[hooked_layer])
                except (AttributeError, ValueError, KeyError, RuntimeError):
                    pass
                del data_hook_layers[hooked_layer]

        for label_layer in live_label_layers:
            if label_layer in hook_layers:
                pass
            else:
                def _paint_callback(event, label_layer=label_layer):
                    self._on_label_layer_paint_for_widget_undo(event, label_layer=label_layer)

                label_layer.events.paint.connect(_paint_callback)
                hook_layers[label_layer] = _paint_callback
            if label_layer not in data_hook_layers and hasattr(label_layer.events, "data"):
                def _data_callback(event, label_layer=label_layer):
                    self._on_label_layer_data_for_widget_undo(event, label_layer=label_layer)

                label_layer.events.data.connect(_data_callback)
                data_hook_layers[label_layer] = _data_callback

        for label_layer in live_label_layers:
            cache = getattr(self, "_label_data_undo_cache", {})
            if label_layer not in cache:
                self._sync_label_data_undo_cache(label_layer)

        self._label_paint_undo_connected = bool(hook_layers or data_hook_layers)
        self._label_paint_hook_layer = None

    def _disconnect_label_paint_undo_hook(self):
        hook_layers = getattr(self, "_label_paint_hook_layers", None)
        if hook_layers is not None:
            for hook_layer, callback in list(hook_layers.items()):
                try:
                    hook_layer.events.paint.disconnect(callback)
                except (ValueError, KeyError, RuntimeError):
                    pass
            hook_layers.clear()
        data_hook_layers = getattr(self, "_label_data_hook_layers", None)
        if data_hook_layers is not None:
            for hook_layer, callback in list(data_hook_layers.items()):
                try:
                    hook_layer.events.data.disconnect(callback)
                except (AttributeError, ValueError, KeyError, RuntimeError):
                    pass
            data_hook_layers.clear()
        hook_layer = getattr(self, "_label_paint_hook_layer", None)
        if hook_layer is not None:
            try:
                hook_layer.events.paint.disconnect(self._on_label_layer_paint_for_widget_undo)
            except (ValueError, KeyError, RuntimeError):
                pass
        self._label_paint_undo_connected = False
        self._label_paint_hook_layer = None
        self._label_data_undo_cache = {}

    def _current_selected_seg_layer(self):
        active_layer = self.viewer.layers.selection.active
        if isinstance(active_layer, self.layer_types["labels"]) and active_layer in self.viewer.layers:
            return active_layer

        lbl_name = self.cb_label_layers.currentText()
        if lbl_name and lbl_name in self.viewer.layers:
            label_layer = self.viewer.layers[lbl_name]
            if isinstance(label_layer, self.layer_types["labels"]):
                return label_layer

        if self.label_layer is not None and self.label_layer in self.viewer.layers:
            return self.label_layer
        return None

    def _history_item_matches_label_layer(self, history_item, label_layer):
        if label_layer is None:
            return True
        item_layer = history_item.get("label_layer")
        if item_layer is label_layer:
            return True
        item_name = history_item.get("label_layer_name")
        return item_name is not None and item_name == getattr(label_layer, "name", None)

    def _sync_label_data_undo_cache(self, label_layer=None):
        label_layer = self.label_layer if label_layer is None else label_layer
        if label_layer is None:
            return
        cache = getattr(self, "_label_data_undo_cache", None)
        if cache is None or not isinstance(cache, dict):
            cache = {}
            self._label_data_undo_cache = cache
        if label_layer not in self.viewer.layers:
            cache.pop(label_layer, None)
            return
        cache[label_layer] = np.asarray(label_layer.data, copy=True)

    def _on_label_layer_data_for_widget_undo(self, event, label_layer=None):
        if getattr(self, "_suppress_widget_label_undo_hooks", False):
            return
        label_layer = getattr(event, "source", None) if label_layer is None else label_layer
        if label_layer is None or label_layer not in self.viewer.layers:
            return
        current_label = np.asarray(label_layer.data)
        cache = getattr(self, "_label_data_undo_cache", {})
        cached_label = cache.get(label_layer)
        if cached_label is None or cached_label.shape != current_label.shape:
            self._sync_label_data_undo_cache(label_layer)
            return
        if np.array_equal(cached_label, current_label):
            return
        self._append_undo_snapshot_with_label_override(cached_label, label_layer=label_layer)
        self._sync_label_data_undo_cache(label_layer)

    def _label_data_before_napari_paint_item(self, history_item, label_layer=None):
        """Reconstruct label array before a napari Labels paint/fill commit."""
        label_layer = self.label_layer if label_layer is None else label_layer
        data = np.asarray(label_layer.data, copy=True)
        for prev_indices, prev_values, _next_values in reversed(history_item):
            data[prev_indices] = prev_values
        return data

    def _append_undo_snapshot_with_label_override(self, label_data_array, label_layer=None):
        """Push a full widget undo snapshot using the given label volume (napari paint pre-state)."""
        snapshot = self._snapshot_state(label_layer=label_layer)
        if snapshot is None:
            return
        snapshot["label_data"] = np.asarray(label_data_array, copy=True)
        self._redo_history.clear()
        self._undo_history.append(snapshot)
        self._update_undo_button_state()

    def _changed_label_ids_from_napari_paint_item(self, history_item):
        old_values = []
        new_values = []
        for _indices, prev_values, next_values in history_item:
            prev_values = np.asarray(prev_values)
            next_values = np.asarray(next_values)
            changed = prev_values != next_values
            if not np.any(changed):
                continue
            old_values.append(prev_values[changed].ravel())
            if next_values.ndim == 0:
                new_values.append(
                    np.full(
                        int(np.count_nonzero(changed)),
                        int(next_values),
                        dtype=np.int64,
                    )
                )
            else:
                new_values.append(next_values[changed].ravel())
        if not old_values or not new_values:
            return None, None
        old_ids = np.unique(np.concatenate(old_values).astype(np.int64, copy=False))
        new_ids = np.unique(np.concatenate(new_values).astype(np.int64, copy=False))
        if new_ids.size != 1:
            return None, None
        new_id = int(new_ids[0])
        old_ids = [int(old_id) for old_id in old_ids if int(old_id) > 0 and int(old_id) != new_id]
        if not old_ids:
            return None, None
        return old_ids, new_id

    def _is_label_layer_fill_mode(self):
        return self._is_label_layer_fill_mode_for_layer(self.label_layer)

    def _is_label_layer_fill_mode_for_layer(self, label_layer):
        if label_layer is None:
            return False
        try:
            return "fill" in str(label_layer.mode).lower()
        except Exception:
            return False

    def _propagate_3d_fill_label_change(self, pre_label, old_ids, new_id, label_layer=None):
        label_layer = self.label_layer if label_layer is None else label_layer
        if label_layer is None or label_layer.ndim != 3:
            return False
        if not self._is_label_layer_fill_mode_for_layer(label_layer):
            return False
        new_id = int(new_id)
        old_ids = [int(old_id) for old_id in np.asarray(old_ids).ravel() if int(old_id) > 0 and int(old_id) != new_id]
        if not old_ids:
            return False
        pre_label = np.asarray(pre_label)
        volume_mask = np.isin(pre_label, old_ids)
        if not np.any(volume_mask):
            return False
        updated = np.asarray(label_layer.data, copy=True)
        updated[volume_mask] = new_id
        with self._suppress_label_paint_undo_hook():
            label_layer.data = updated
            label_layer.refresh()
        return True

    def _on_label_layer_paint_for_widget_undo(self, event, label_layer=None):
        if getattr(self, "_suppress_widget_label_undo_hooks", False):
            return
        label_layer = getattr(event, "source", None) if label_layer is None else label_layer
        if label_layer is None:
            label_layer = getattr(self, "_label_paint_hook_layer", None) or getattr(self, "label_layer", None)
        if label_layer is None:
            return
        history_item = getattr(event, "value", None)
        if not history_item:
            return
        try:
            pre_label = self._label_data_before_napari_paint_item(history_item, label_layer=label_layer)
        except Exception:
            return
        if label_layer in self.viewer.layers:
            cache = getattr(self, "_label_data_undo_cache", {})
            cached_label = cache.get(label_layer)
            if cached_label is None or np.array_equal(cached_label, pre_label):
                self._append_undo_snapshot_with_label_override(pre_label, label_layer=label_layer)
        old_ids, new_id = self._changed_label_ids_from_napari_paint_item(history_item)
        if old_ids is not None:
            self._propagate_3d_fill_label_change(pre_label, old_ids, new_id, label_layer=label_layer)
        self._sync_label_data_undo_cache(label_layer)

    def _snapshot_state(self, label_layer=None):
        label_layer = self.label_layer if label_layer is None else label_layer
        if label_layer is None:
            return None
        if label_layer not in self.viewer.layers:
            return None
        is_session_label_layer = label_layer is self.label_layer
        return {
            "label_layer": label_layer,
            "label_layer_name": label_layer.name,
            "is_session_label_layer": is_session_label_layer,
            "label_data": np.array(label_layer.data, copy=True),
            "selected_label": int(label_layer.selected_label),
            "points": copy.deepcopy(self.points),
            "bboxes": copy.deepcopy(self.bboxes),
            "logits": copy.deepcopy(self.sam_logits),
            "point_label": self.point_label,
            "old_points": copy.deepcopy(self.old_points),
        }

    def _apply_history_state(self, history_item):
        if history_item is None:
            return

        label_layer = history_item.get("label_layer")
        if label_layer is None or label_layer not in self.viewer.layers:
            label_name = history_item.get("label_layer_name")
            if not label_name or label_name not in self.viewer.layers:
                return
            label_layer = self.viewer.layers[label_name]
        if not isinstance(label_layer, self.layer_types["labels"]):
            return

        with self._suppress_label_paint_undo_hook(label_layer=label_layer):
            label_layer.data = np.array(history_item["label_data"], copy=True)
            label_layer.selected_label = int(history_item["selected_label"])

        if label_layer is self.label_layer:
            self.points = copy.deepcopy(history_item["points"])
            self.point_label = history_item["point_label"]
            self.sam_logits = copy.deepcopy(history_item["logits"])
            self.bboxes = copy.deepcopy(history_item["bboxes"])
            self.old_points = copy.deepcopy(history_item["old_points"])

        if label_layer is self.label_layer and self.points_layer is not None:
            self.update_points_layer(self.points)
        if label_layer is self.label_layer and self.bbox_layer is not None:
            self.update_bbox_layer(self.bboxes)
        label_layer.refresh()
        self._update_undo_button_state()

    def _save_history(self, history_item=None, label_layer=None):
        snapshot = self._snapshot_state(label_layer=label_layer)
        if snapshot is None:
            return
        self._redo_history.clear()
        self._undo_history.append(snapshot)
        self._update_undo_button_state()

    def _restore_history(self, before, after, label_layer=None):
        if len(before) == 0:
            return False

        skipped_items = []
        history_item = None
        while len(before) > 0:
            candidate = before.pop()
            if self._history_item_matches_label_layer(candidate, label_layer):
                history_item = candidate
                break
            skipped_items.append(candidate)

        for skipped_item in reversed(skipped_items):
            before.append(skipped_item)

        if history_item is None:
            return False

        current_state = self._snapshot_state(label_layer=label_layer or history_item.get("label_layer"))
        if current_state is not None:
            after.append(current_state)
        self._apply_history_state(history_item)
        return True

    def undo(self, label_layer=None):
        return self._restore_history(self._undo_history, self._redo_history, label_layer=label_layer)

    def redo(self, label_layer=None):
        return self._restore_history(self._redo_history, self._undo_history, label_layer=label_layer)

    def _undo_last_action(self):
        label_layer = self._current_selected_seg_layer()
        if label_layer is None:
            show_warning("Select a labels layer before undoing.")
            return
        if self.undo(label_layer=label_layer):
            self._append_click_history(
                "button",
                "undo",
                neuron_label=int(label_layer.selected_label),
            )
        else:
            show_info("No more actions to undo.")

    def _redo_last_action(self):
        label_layer = self._current_selected_seg_layer()
        if label_layer is None:
            show_warning("Select a labels layer before redoing.")
            return
        if self.redo(label_layer=label_layer):
            self._append_click_history(
                "button",
                "redo",
                neuron_label=int(label_layer.selected_label),
            )
        else:
            show_info("No more actions to redo.")

    def _update_undo_button_state(self):
        label_layer = self._current_selected_seg_layer()
        history = getattr(self, "_undo_history", [])
        has_undo = any(self._history_item_matches_label_layer(item, label_layer) for item in history)
        self.btn_undo.setEnabled(label_layer is not None and has_undo)

    def _load_model_from_checkpoints(self, *, notify=True):
        model_types = list(UniSPAC_MODELS.keys())
        model_type = model_types[self.cb_model_type.currentIndex()]
        self.loaded_model = None
        self.is_2d_model_loaded = False
        self.is_3d_model_loaded = False
        self.UniSPAC2D_model = None
        self.UniSPAC3D_model = None
        self._set_model_load_status("2d", False, filename=None, message="Not loaded")
        self._set_model_load_status("3d", False, filename=None, message="Not loaded")

        UniSPAC_2D_path = self.get_2d_weights_path()
        self.selected_checkpoint_paths["weights_2d"] = Path(UniSPAC_2D_path)
        extra_dirs = self._extra_checkpoint_dirs()
        try:
            self.UniSPAC2D_model = segEM2d.load_from_checkpoint(
                UniSPAC_2D_path,
                map_location=self.device,
                extra_dirs=extra_dirs,
            )
        except Exception:
            self._set_model_load_status("2d", False, filename=UniSPAC_2D_path, message="Load failed")
            raise
        self.is_2d_model_loaded = True
        self._set_model_load_status("2d", True, filename=UniSPAC_2D_path, message="Loaded")
        if not self.available_2d_checkpoint_paths:
            self.available_2d_checkpoint_paths = [Path(UniSPAC_2D_path)]
            self._checkpoint_scan_root = Path(UniSPAC_2D_path).parent
        print("Pretrained 2d model loaded to {}!".format(self.device))

        try:
            UniSPAC_3D_path = self.get_3d_weights_path()
            self.selected_checkpoint_paths["weights_3d"] = Path(UniSPAC_3D_path)
            self.UniSPAC3D_model = segEM_3d_trace.load_from_checkpoint(
                UniSPAC_3D_path,
                map_location=self.device,
                extra_dirs=extra_dirs,
            )
            self.is_3d_model_loaded = True
            self._set_model_load_status("3d", True, filename=UniSPAC_3D_path, message="Loaded")
            print("Pretrained 3d model loaded!")
        except Exception as exc:
            failed_3d_path = self.selected_checkpoint_paths.get("weights_3d")
            self.selected_checkpoint_paths["weights_3d"] = None
            self._set_model_load_status("3d", False, filename=failed_3d_path, message="Load failed")
            if notify:
                show_warning("3D checkpoint could not be loaded. 2D inference remains available.\n{}".format(exc))

        if notify:
            if self.is_3d_model_loaded:
                show_info("Pretrained UniSPAC 2D/3D loaded to {}!".format(self.device))
            else:
                show_info("Pretrained UniSPAC 2D loaded to {}!. 3D tracing is unavailable.".format(self.device))
        self.loaded_model = model_type
        self._update_online_learning_button_state()
        self._refresh_2d_checkpoint_selector()

    def _load_selected_2d_checkpoint_only(self):
        UniSPAC_2D_path = self.get_2d_weights_path()
        self.selected_checkpoint_paths["weights_2d"] = Path(UniSPAC_2D_path)
        extra_dirs = self._extra_checkpoint_dirs()
        try:
            loaded_2d = segEM2d.load_from_checkpoint(
                UniSPAC_2D_path,
                map_location=self.device,
                extra_dirs=extra_dirs,
            )
        except Exception:
            self._set_model_load_status("2d", False, filename=UniSPAC_2D_path, message="Load failed")
            raise

        self.UniSPAC2D_model = loaded_2d
        self.is_2d_model_loaded = True
        self._set_model_load_status("2d", True, filename=UniSPAC_2D_path, message="Loaded")
        self._reset_interactive_teacher_cache()
        print("Pretrained 2d model loaded to {}!".format(self.device))
        show_info(
            "Loaded 2D checkpoint: {}. 3D model unchanged{}.".format(
                Path(UniSPAC_2D_path).name,
                "" if self.is_3d_model_loaded else " (3D currently unavailable)",
            )
        )
        self._refresh_2d_checkpoint_selector()
        self._update_online_learning_button_state()

    def _extra_checkpoint_dirs(self):
        return self.checkpoint_search_dirs or None

    def _checkpoint_dialog_start_dir(self):
        for checkpoint_path in self.selected_checkpoint_paths.values():
            if checkpoint_path is not None:
                return str(Path(checkpoint_path).parent)
        if self.checkpoint_search_dirs:
            return self.checkpoint_search_dirs[0]
        return ""

    def _select_checkpoint_files(self):
        selected_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select UniSPAC checkpoint file(s)",
            self._checkpoint_dialog_start_dir(),
            "Checkpoint files (*.model *.ckpt *.pth *.pt);;All files (*)",
        )
        if not selected_files:
            return None
        return [Path(path) for path in selected_files]

    def _selected_2d_checkpoint_from_selector(self):
        index = self.cb_checkpoint_2d.currentIndex()
        if index < 0 or index >= len(self.available_2d_checkpoint_paths):
            return None
        return Path(self.available_2d_checkpoint_paths[index])

    def _display_label_for_2d_checkpoint(self, path):
        """Show folder path under scan root; root-level files show filename."""
        path = Path(path)
        root = getattr(self, "_checkpoint_scan_root", None)
        if root is None:
            return path.name
        try:
            rel = path.relative_to(root)
        except ValueError:
            return path.name
        if len(rel.parts) == 1:
            return rel.name
        dir_parts = rel.parts[:-1]
        dir_label = " / ".join(dir_parts)
        same_parent = sum(
            1 for x in self.available_2d_checkpoint_paths if Path(x).parent == path.parent
        )
        if same_parent > 1:
            return "{} — {}".format(dir_label, path.name)
        return dir_label

    def _refresh_2d_checkpoint_selector(self):
        current_selected = self.selected_checkpoint_paths.get("weights_2d")
        current_selected = Path(current_selected) if current_selected is not None else None

        self.cb_checkpoint_2d.blockSignals(True)
        self.cb_checkpoint_2d.clear()
        if not self.available_2d_checkpoint_paths:
            self.cb_checkpoint_2d.addItem("No segEM2d checkpoints loaded")
            self.cb_checkpoint_2d.setEnabled(False)
            self.cb_checkpoint_2d.blockSignals(False)
            return

        for checkpoint_path in self.available_2d_checkpoint_paths:
            p = Path(checkpoint_path)
            self.cb_checkpoint_2d.addItem(self._display_label_for_2d_checkpoint(p))

        if current_selected is not None:
            for idx, checkpoint_path in enumerate(self.available_2d_checkpoint_paths):
                if Path(checkpoint_path) == current_selected:
                    self.cb_checkpoint_2d.setCurrentIndex(idx)
                    break
        self.cb_checkpoint_2d.setEnabled(not self.is_active)
        self.cb_checkpoint_2d.blockSignals(False)
        sel = self._selected_2d_checkpoint_from_selector()
        self.cb_checkpoint_2d.setToolTip(str(sel) if sel is not None else "")

    def _on_selected_2d_checkpoint_changed(self, _index):
        checkpoint_path = self._selected_2d_checkpoint_from_selector()
        if checkpoint_path is None:
            return
        self.cb_checkpoint_2d.setToolTip(str(checkpoint_path))

        current = self.selected_checkpoint_paths.get("weights_2d")
        if current is not None and Path(current).resolve() == Path(checkpoint_path).resolve():
            return
        if not self.available_2d_checkpoint_paths:
            return

        previous_model_2d = self.UniSPAC2D_model
        previous_loaded_2d = self.is_2d_model_loaded
        previous_selected_2d = self.selected_checkpoint_paths.get("weights_2d")
        previous_status_2d = dict(self.model_load_status["2d"])

        self.selected_checkpoint_paths["weights_2d"] = Path(checkpoint_path)
        self.cb_model_type.setEnabled(False)
        self.btn_load_model_folder.setEnabled(False)
        self.cb_checkpoint_2d.setEnabled(False)
        try:
            self._load_selected_2d_checkpoint_only()
            self._append_click_history(
                "button",
                "switch_2d_checkpoint",
                detail=str(checkpoint_path),
            )
        except Exception as exc:
            self.UniSPAC2D_model = previous_model_2d
            self.is_2d_model_loaded = previous_loaded_2d
            self.selected_checkpoint_paths["weights_2d"] = previous_selected_2d
            self.model_load_status["2d"] = previous_status_2d
            self._refresh_model_status_labels()
            show_warning("Failed to load 2D checkpoint: {}".format(exc))
            self._refresh_2d_checkpoint_selector()
        finally:
            self.update_model_type_combobox()
            self.cb_model_type.setEnabled(True)
            self.btn_load_model_folder.setEnabled(True)
            self.cb_checkpoint_2d.setEnabled(bool(self.available_2d_checkpoint_paths) and not self.is_active)
            self._check_activate_btn()

    def _infer_checkpoint_role(self, checkpoint_path):
        checkpoint_name = Path(checkpoint_path).name.lower()
        if "segem3d_trace" in checkpoint_name or "segem3d" in checkpoint_name:
            return "weights_3d"
        if "segem2d" in checkpoint_name:
            return "weights_2d"
        if "acrlsd" in checkpoint_name:
            return "backbone"
        return "unknown"

    def _configure_selected_checkpoints(self, selected_files):
        checkpoint_paths = {"weights_2d": None, "weights_3d": None}
        search_dirs = []
        unknown_files = []

        for checkpoint_path in selected_files:
            checkpoint_path = Path(checkpoint_path).expanduser()
            role = self._infer_checkpoint_role(checkpoint_path)
            if role in checkpoint_paths:
                if checkpoint_paths[role] is not None and checkpoint_paths[role] != checkpoint_path:
                    label = "2D" if role == "weights_2d" else "3D"
                    raise ValueError("Please select only one {} segEM checkpoint file.".format(label))
                checkpoint_paths[role] = checkpoint_path
            elif role == "unknown":
                unknown_files.append(checkpoint_path.name)

            search_dirs.append(str(checkpoint_path.parent))

        if checkpoint_paths["weights_2d"] is None:
            raise ValueError(
                "Please select a segEM2d checkpoint file. "
                "ACRLSD checkpoints are backbone files and will be resolved automatically from the selected file directory when needed."
            )

        self.selected_checkpoint_paths = checkpoint_paths
        self.checkpoint_search_dirs = list(dict.fromkeys(search_dirs))

        if unknown_files:
            show_warning(
                "Ignored unrecognized checkpoint file(s): {}.".format(", ".join(unknown_files))
            )

    def _selected_checkpoint_summary(self):
        parts = []
        checkpoint_2d = self.selected_checkpoint_paths.get("weights_2d")
        checkpoint_3d = self.selected_checkpoint_paths.get("weights_3d")
        if checkpoint_2d is not None:
            parts.append("2D={}".format(Path(checkpoint_2d).name))
        if checkpoint_3d is not None:
            parts.append("3D={}".format(Path(checkpoint_3d).name))
        return ", ".join(parts) if parts else "none"

    def get_weights_path(self,):
        return self.get_2d_weights_path(), self.get_3d_weights_path()

    def get_2d_weights_path(self,):
        checkpoint_path = self.selected_checkpoint_paths.get("weights_2d")
        if checkpoint_path is not None:
            return checkpoint_path
        model_types = list(UniSPAC_MODELS.keys())
        model_type = model_types[self.cb_model_type.currentIndex()]
        return get_widget_2d_checkpoint_path(
            model_type,
            extra_dirs=self._extra_checkpoint_dirs(),
        )

    def get_3d_weights_path(self,):
        checkpoint_path = self.selected_checkpoint_paths.get("weights_3d")
        if checkpoint_path is not None:
            return checkpoint_path
        model_types = list(UniSPAC_MODELS.keys())
        model_type = model_types[self.cb_model_type.currentIndex()]
        return get_widget_3d_checkpoint_path(
            model_type,
            extra_dirs=self._extra_checkpoint_dirs(),
        )

    def get_cached_weight_types(self, model_types):
        return get_cached_widget_model_types(
            model_types,
            extra_dirs=self._extra_checkpoint_dirs(),
        )

    def _reset_online_learning_session(self):
        self._online_learning_records = []
        self._online_learning_recorded_label_ids = set()
        self._online_learning_prev_selected_label = None
        if hasattr(self, "list_online_neurons"):
            self.list_online_neurons.clear()
        self._update_online_learning_button_state()

    def _update_online_learning_button_state(self):
        n = len(getattr(self, "_online_learning_records", []))
        learn_ok = (
            bool(getattr(self, "is_active", False))
            and getattr(self, "UniSPAC2D_model", None) is not None
            and bool(getattr(self, "is_2d_model_loaded", False))
            and n >= ONLINE_LEARN_MIN_NEURONS
        )
        self.btn_online_learn.setEnabled(learn_ok)
        if learn_ok:
            self.btn_online_learn.setText("Run online learning ({} neurons)".format(n))
        else:
            self.btn_online_learn.setText(
                "Online learning (need ≥{}, have {})".format(ONLINE_LEARN_MIN_NEURONS, n)
            )
        add_ok = bool(getattr(self, "is_active", False)) and bool(
            getattr(self, "is_2d_model_loaded", False)
        )
        self.btn_online_add_current.setEnabled(add_ok)
        self.btn_online_clear_list.setEnabled(add_ok and n > 0)

    def _disconnect_online_learning_hooks(self):
        if getattr(self, "label_layer", None) is None:
            self._online_learning_sel_label_connected = False
            return
        emitter = getattr(getattr(self.label_layer, "events", None), "selected_label", None)
        if emitter is not None and getattr(self, "_online_learning_sel_label_connected", False):
            try:
                emitter.disconnect(self._on_online_learning_selected_label_changed)
            except (TypeError, ValueError, RuntimeError):
                pass
        self._online_learning_sel_label_connected = False

    def _setup_online_learning_hooks(self):
        self._disconnect_online_learning_hooks()
        if self.label_layer is None:
            return
        try:
            self._online_learning_prev_selected_label = int(self.label_layer.selected_label)
        except Exception:
            self._online_learning_prev_selected_label = None
        emitter = getattr(getattr(self.label_layer, "events", None), "selected_label", None)
        if emitter is not None and hasattr(emitter, "connect"):
            emitter.connect(self._on_online_learning_selected_label_changed)
            self._online_learning_sel_label_connected = True

    def _on_online_learning_selected_label_changed(self, _event=None):
        if not self.is_active or self.label_layer is None:
            return
        if self.annotator_mode == AnnotatorMode.AUTO:
            return
        try:
            new = int(self.label_layer.selected_label)
        except Exception:
            return
        old = self._online_learning_prev_selected_label
        self._online_learning_prev_selected_label = new
        if old is None or old <= 0 or old == new:
            return
        self._record_neuron_to_online_learning_buffer(old, automatic=True)

    def _label_has_positive_point_prompt(self, label_id):
        for _coords, is_pos in self.points.get(label_id, []):
            if is_pos:
                return True
        return False

    def _auto_positive_prompt_points_from_mask(self, mask, max_components=8):
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return []
        cc = label_cca(mask.astype(np.uint8), connectivity=1)
        component_ids = [int(v) for v in np.unique(cc) if int(v) > 0]
        if not component_ids:
            anchor = self._prompt_anchor_from_existing_mask(mask)
            return [anchor] if anchor is not None else []
        component_ids.sort(key=lambda cid: int(np.sum(cc == cid)), reverse=True)
        points = []
        for cid in component_ids[: int(max_components)]:
            anchor = self._prompt_anchor_from_existing_mask(cc == cid)
            if anchor is not None:
                points.append(anchor)
        return points

    def _auto_online_prompt_points_for_label(self, point_label, x_coord=None):
        if self.label_layer is None or self.image_layer is None:
            return [], []
        if self.image_layer.ndim == 2:
            mask = np.asarray(self.label_layer.data) == int(point_label)
        else:
            if x_coord is None:
                return [], []
            mask = np.asarray(self.label_layer.data[int(x_coord)]) == int(point_label)
        return self._auto_positive_prompt_points_from_mask(mask), []

    def _build_online_padded_point_map_numpy(self, point_label, x_coord=None, *, allow_auto_prompt=False):
        positive_points, negative_points = self._get_prompt_points_for_label(point_label, x_coord=x_coord)
        if not positive_points and allow_auto_prompt:
            positive_points, negative_points = self._auto_online_prompt_points_for_label(point_label, x_coord=x_coord)
        if not positive_points:
            return None, 0, 0
        prompt_points = positive_points + negative_points
        prompt_labels = [1] * len(positive_points) + [0] * len(negative_points)
        padded_prompt_points = self._points_to_padded_prompt_space(prompt_points)
        ph, pw = int(self.raw_tensors.shape[-2]), int(self.raw_tensors.shape[-1])
        point_map = self.generate_gaussian_matrix(
            padded_prompt_points,
            prompt_labels,
            ph,
            pw,
            theta=30.0,
        )
        return np.asarray(point_map, dtype=np.float32).reshape(1, 1, ph, pw), len(positive_points), len(negative_points)

    def _record_neuron_to_online_learning_buffer(self, label_id, *, automatic=False, allow_auto_prompt=False):
        label_id = int(label_id)
        if not self.is_active or self.label_layer is None or self.raw_tensors is None:
            if not automatic:
                show_warning("Activate UniSPAC and load the image first.")
            return False
        if label_id <= 0:
            return False
        if label_id in self._online_learning_recorded_label_ids:
            if not automatic:
                show_warning("Label {} is already in the online-learning list.".format(label_id))
            return False
        slices_entries = []
        ph, pw = int(self.raw_tensors.shape[-2]), int(self.raw_tensors.shape[-1])

        if self.image_layer.ndim == 2:
            h0, w0 = int(self.image_layer.data.shape[0]), int(self.image_layer.data.shape[1])
            lab = np.asarray(self.label_layer.data)
            if not np.any(lab == label_id):
                if not automatic:
                    show_warning("No mask pixels for label {}.".format(label_id))
                return False
            tgt = np.zeros((1, 1, ph, pw), dtype=np.float32)
            tgt[0, 0, 16 : 16 + h0, 16 : 16 + w0] = (lab == label_id).astype(np.float32)
            labels = np.zeros((1, 1, ph, pw), dtype=np.int32)
            labels[0, 0, 16 : 16 + h0, 16 : 16 + w0] = lab.astype(np.int32, copy=False)
            raw = self.raw_tensors.detach().cpu().float().numpy()
            slices_entries.append(
                {
                    "z": None,
                    "label_id": int(label_id),
                    "raw": raw.astype(np.float32),
                    "target": tgt,
                    "labels": labels,
                    "prompt_source": "synthetic_one_click",
                }
            )
        else:
            z_max = int(self.label_layer.data.shape[0])
            for z in range(z_max):
                lab = np.asarray(self.label_layer.data[z])
                if not np.any(lab == label_id):
                    continue
                h0, w0 = int(lab.shape[0]), int(lab.shape[1])
                tgt = np.zeros((1, 1, ph, pw), dtype=np.float32)
                tgt[0, 0, 16 : 16 + h0, 16 : 16 + w0] = (lab == label_id).astype(np.float32)
                labels = np.zeros((1, 1, ph, pw), dtype=np.int32)
                labels[0, 0, 16 : 16 + h0, 16 : 16 + w0] = lab.astype(np.int32, copy=False)
                raw = self.raw_tensors[:, :, z, :, :].detach().cpu().float().numpy()
                slices_entries.append(
                    {
                        "z": z,
                        "label_id": int(label_id),
                        "raw": raw.astype(np.float32),
                        "target": tgt,
                        "labels": labels,
                        "prompt_source": "synthetic_one_click",
                    }
                )

        if not slices_entries:
            if not automatic:
                show_warning("No slices with mask for label {}.".format(label_id))
            return False

        self._online_learning_records.append({"label_id": label_id, "slices": slices_entries})
        self._online_learning_recorded_label_ids.add(label_id)
        desc = "Label {} ({} slices)".format(label_id, len(slices_entries))
        self.list_online_neurons.addItem(desc)
        self._update_online_learning_button_state()
        if not automatic:
            show_info("Recorded {} for online learning.".format(desc))
        return True

    def _on_online_add_current_neuron(self):
        if not self.is_active or self.label_layer is None:
            show_warning("Activate UniSPAC first.")
            return
        lid = int(self.label_layer.selected_label)
        if lid <= 0:
            show_warning("Select a neuron label greater than 0.")
            return
        if self._record_neuron_to_online_learning_buffer(
            lid,
            automatic=False,
            allow_auto_prompt=True,
        ):
            self._append_click_history(
                "button",
                "online_add_neuron",
                neuron_label=lid,
            )

    def _on_online_clear_recorded_neurons(self):
        if not self.is_active:
            return
        had_records = len(self._online_learning_records) > 0
        self._online_learning_records = []
        self._online_learning_recorded_label_ids = set()
        self.list_online_neurons.clear()
        self._update_online_learning_button_state()
        if had_records:
            self._append_click_history("button", "online_clear_list", detail="cleared_recorded_neurons")
        show_info("Online-learning neuron list cleared.")

    def _flatten_online_learning_dataset(self):
        flat = []
        for rec in self._online_learning_records:
            flat.extend(rec["slices"])
        return flat

    def _on_online_learn_clicked(self):
        if self.UniSPAC2D_model is None or not self.is_2d_model_loaded:
            show_warning("Load segEM2d first.")
            return
        flat = self._flatten_online_learning_dataset()
        if len(flat) < 1:
            show_warning("No training samples in the list.")
            return

        base_ckpt = self.selected_checkpoint_paths.get("weights_2d")
        if base_ckpt is None:
            base_ckpt = Path(self.get_2d_weights_path())
        else:
            base_ckpt = Path(base_ckpt)

        out_dir = base_ckpt.parent / "{}_{}_{}neurons".format(
            datetime.now().strftime("%Y%m%d_%H%M%S"),
            slugify_filename_component(self.image_name or "image"),
            len(self._online_learning_records),
        )
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_warning("Could not create output directory: {}".format(exc))
            return
        out_file = out_dir / "segEM2d_mask_head_online.model"

        progress = QProgressDialog("Online learning…", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()

        cancelled = {"v": False}

        def _cancelled():
            return bool(cancelled["v"])

        def _progress_cb(step, total, loss):
            if progress.wasCanceled():
                cancelled["v"] = True
                return
            pct = int(100 * float(step) / max(float(total), 1.0))
            progress.setValue(min(max(pct, 0), 99))
            progress.setLabelText("Online learning… loss={:.4f}".format(loss))
            QApplication.processEvents()

        n_flat = len(flat)
        mem_bs = min(1, max(0, n_flat - 1))

        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        try:
            stats = train_mask_head_online(
                self.UniSPAC2D_model,
                flat,
                device=self.device,
                epochs=36,
                batch_size=1,
                memory_batch_size=mem_bs,
                max_train_side=384,
                crop_margin=160,
                prompt_theta=30.0,
                prompt_point_thre=0.2,
                prompt_center_bias=0.45,
                prompt_variants_per_sample=1,
                far_foreground_boost=2.0,
                augment_flip=True,
                weight_recall=0.80,
                weight_far_recall=0.60,
                hard_example_loss_bonus=0.40,
                progress_callback=_progress_cb,
                cancel_check=_cancelled,
            )
        except Exception as exc:
            progress.reset()
            show_warning("Online learning failed: {}".format(exc))
            return

        progress.setValue(100)
        QApplication.processEvents()

        if cancelled["v"]:
            try:
                self.UniSPAC2D_model = segEM2d.load_from_checkpoint(
                    str(base_ckpt),
                    map_location=self.device,
                    extra_dirs=self._extra_checkpoint_dirs(),
                )
                self._reset_interactive_teacher_cache()
            except Exception:
                show_warning(
                    "Online learning was cancelled and the mask head may be partially updated. "
                    "Reload the 2D checkpoint manually."
                )
            else:
                show_warning("Online learning was cancelled; restored the 2D mask head from the base checkpoint.")
            return

        manifest = {
            "created_utc": datetime.utcnow().isoformat() + "Z",
            "base_2d_checkpoint": base_ckpt.name,
            "output_directory": str(out_dir),
            "num_neurons": len(self._online_learning_records),
            "num_slice_samples": n_flat,
            "image_layer": self.image_name,
            "train_stats": stats,
            "algorithm": "mask_head_only_randomized_one_click_far_recall_agem_adaptive_crop_flip_aug",
        }
        try:
            save_online_mask_head_checkpoint(
                destination_path=out_file,
                base_checkpoint_path=base_ckpt,
                model=self.UniSPAC2D_model,
                manifest=manifest,
            )
        except Exception as exc:
            show_warning("Saving checkpoint failed: {}".format(exc))
            return

        self._reset_interactive_teacher_cache()
        self._append_click_history(
            "button",
            "online_learn",
            detail="neurons={} samples={} saved={}".format(
                len(self._online_learning_records),
                n_flat,
                out_file.name,
            ),
        )
        show_info(
            "Online learning finished. Checkpoint saved to:\n{}\n\n"
            "The in-memory 2D model uses the updated mask head. To reuse later, load {} from that folder.".format(
                out_file,
                out_file.name,
            )
        )

    # def _myfilter(self, row, parent):
    #     return "<hidden>" not in self.viewer.layers[row].name