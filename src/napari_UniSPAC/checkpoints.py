import os
import sys
import sysconfig
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
INSTALL_CHECKPOINT_DIR = Path(sysconfig.get_path("data")) / "checkpoints"
PREFIX_CHECKPOINT_DIRS = [
    Path(sys.prefix) / "checkpoints",
    Path(sys.exec_prefix) / "checkpoints",
]

WIDGET_MODEL_CHECKPOINTS = {
    "UniSPAC (human test)": {
        "weights_2d": [
            "segEM2d_leaveout_human_holdoutVal16_neo_wb1.0_wd1.0_wbd0.3_Best_in_val.model",
            "segEM2d_human_test_Best_in_val.model",
        ],
        "weights_3d": [
            "segEM3d_trace_leaveout_human_holdoutVal16_neo_wb1.0_wd1.0_wbd0.3_Best_in_val.model",
            "segEM3d_trace_human_test_Best_in_val.model",
        ],
    },
}

SEGEM3D_CHECKPOINTS = {
    "weights_2d": WIDGET_MODEL_CHECKPOINTS["UniSPAC (human test)"]["weights_2d"],
    "weights_3d": WIDGET_MODEL_CHECKPOINTS["UniSPAC (human test)"]["weights_3d"],
}


def _candidate_checkpoint_dirs(extra_dirs=None):
    candidate_dirs = []

    if extra_dirs:
        candidate_dirs.extend(Path(directory).expanduser() for directory in extra_dirs if directory)

    env_dir = os.environ.get("NAPARI_UNISPAC_CHECKPOINT_DIR")
    if env_dir:
        candidate_dirs.append(Path(env_dir).expanduser())

    candidate_dirs.extend(
        [
            PACKAGE_DIR / "checkpoints",
            REPO_CHECKPOINT_DIR,
            INSTALL_CHECKPOINT_DIR,
            *PREFIX_CHECKPOINT_DIRS,
            Path.cwd() / "checkpoints",
        ]
    )

    unique_dirs = []
    seen = set()
    for directory in candidate_dirs:
        normalized = directory.resolve(strict=False)
        key = str(normalized)
        if key in seen:
            continue
        seen.add(key)
        unique_dirs.append(normalized)
    return unique_dirs


def _resolve_required_path(candidates, label, extra_dirs=None):
    searched_paths = []
    for checkpoint_dir in _candidate_checkpoint_dirs(extra_dirs=extra_dirs):
        for filename in candidates:
            checkpoint_path = checkpoint_dir / filename
            searched_paths.append(checkpoint_path)
            if checkpoint_path.is_file():
                return checkpoint_path

    tried_list = "\n".join(str(path) for path in searched_paths)
    raise FileNotFoundError(
        f"Missing UniSPAC checkpoint for {label}.\n"
        f"Tried:\n{tried_list}\n"
        "You can also set NAPARI_UNISPAC_CHECKPOINT_DIR to point to your checkpoint directory."
    )


def resolve_checkpoint_reference(saved_path, label="checkpoint", extra_dirs=None):
    if not saved_path:
        raise FileNotFoundError("Missing reference path for {}.".format(label))

    candidate_paths = []
    path_obj = Path(saved_path).expanduser()
    candidate_paths.append(path_obj)
    candidate_paths.append(Path(path_obj.name))

    searched_paths = []
    for candidate_path in candidate_paths:
        if candidate_path.is_absolute():
            searched_paths.append(candidate_path)
            if candidate_path.is_file():
                return candidate_path
            continue

        for checkpoint_dir in _candidate_checkpoint_dirs(extra_dirs=extra_dirs):
            resolved_path = checkpoint_dir / candidate_path
            searched_paths.append(resolved_path)
            if resolved_path.is_file():
                return resolved_path

    tried_list = "\n".join(str(path) for path in searched_paths)
    raise FileNotFoundError(
        f"Missing UniSPAC reference checkpoint for {label}.\n"
        f"Tried:\n{tried_list}\n"
        "Please place the referenced checkpoint in the selected checkpoint directory or set NAPARI_UNISPAC_CHECKPOINT_DIR."
    )


def get_widget_checkpoint_paths(model_type, extra_dirs=None):
    checkpoint_names = WIDGET_MODEL_CHECKPOINTS[model_type]
    return (
        _resolve_required_path(checkpoint_names["weights_2d"], f"{model_type} 2D model", extra_dirs=extra_dirs),
        _resolve_required_path(checkpoint_names["weights_3d"], f"{model_type} 3D model", extra_dirs=extra_dirs),
    )


def get_widget_2d_checkpoint_path(model_type, extra_dirs=None):
    checkpoint_names = WIDGET_MODEL_CHECKPOINTS[model_type]
    return _resolve_required_path(checkpoint_names["weights_2d"], f"{model_type} 2D model", extra_dirs=extra_dirs)


def get_widget_3d_checkpoint_path(model_type, extra_dirs=None):
    checkpoint_names = WIDGET_MODEL_CHECKPOINTS[model_type]
    return _resolve_required_path(checkpoint_names["weights_3d"], f"{model_type} 3D model", extra_dirs=extra_dirs)


def get_cached_widget_model_types(model_types, extra_dirs=None):
    cached_weight_types = {}
    checkpoint_dirs = _candidate_checkpoint_dirs(extra_dirs=extra_dirs)
    for model_type in model_types:
        checkpoint_names = WIDGET_MODEL_CHECKPOINTS[model_type]
        cached_weight_types[model_type] = any(
            (checkpoint_dir / filename).is_file()
            for checkpoint_dir in checkpoint_dirs
            for filename in checkpoint_names["weights_2d"]
        )

    return cached_weight_types


def get_segem3d_checkpoint_paths():
    return (
        _resolve_required_path(SEGEM3D_CHECKPOINTS["weights_2d"], "segEM3d 2D model"),
        _resolve_required_path(SEGEM3D_CHECKPOINTS["weights_3d"], "segEM3d 3D model"),
    )
