"""
2D instance segmentation from predicted boundary affinities (watershed + waterz).

Matches the pipeline in UniSPAC's test_ACRLSD_2d_neo.py / segment.ipynb.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import distance_transform_edt, label as scipy_label, maximum_filter
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

try:
    import waterz
except ImportError:
    waterz = None

_waterz_agglomerate_fail_logged = False

logger = logging.getLogger(__name__)


def _report_progress(progress_callback, step: int, total: int, message: str) -> None:
    if progress_callback is not None:
        progress_callback(int(step), int(total), str(message))


def _waterz_progress_thresholds(target_threshold: float, *, min_threshold: float = 0.30, steps: int = 8) -> list[float]:
    target_threshold = float(target_threshold)
    start_threshold = min(float(min_threshold), target_threshold)
    if target_threshold <= start_threshold + 1e-6:
        return [target_threshold]
    thresholds = np.linspace(start_threshold, target_threshold, int(max(2, steps)), dtype=np.float32)
    thresholds[-1] = np.float32(target_threshold)
    return [float(thr) for thr in thresholds]


def _segmentation_total_steps(use_waterz_agglomerate: bool, waterz_threshold: float) -> tuple[list[float], int]:
    thresholds = _waterz_progress_thresholds(waterz_threshold) if use_waterz_agglomerate and waterz is not None else []
    return thresholds, 6 + len(thresholds) + 1


def _watershed_from_boundary_distance(
    boundary_distances: np.ndarray,
    boundary_mask: np.ndarray,
    *,
    id_offset: int = 0,
    min_seed_distance: int = 10,
    progress_callback=None,
    progress_total: int = 6,
    label_prefix: str = "Everything",
) -> tuple[np.ndarray, int]:
    _report_progress(progress_callback, 3, progress_total, f"{label_prefix}: watershed finding seeds")
    max_filtered = maximum_filter(boundary_distances, size=min_seed_distance)
    maxima = max_filtered == boundary_distances
    seeds, n = scipy_label(maxima)
    if n == 0:
        _report_progress(progress_callback, progress_total, progress_total, f"{label_prefix}: watershed done")
        return np.zeros(boundary_distances.shape, dtype=np.uint64), id_offset
    seeds[seeds != 0] += id_offset
    inv_dt = boundary_distances.max() - boundary_distances
    _report_progress(progress_callback, 4, progress_total, f"{label_prefix}: running watershed")
    fragments = watershed(inv_dt, markers=seeds, mask=boundary_mask)
    _report_progress(progress_callback, progress_total, progress_total, f"{label_prefix}: watershed done")
    return fragments.astype(np.uint64), int(n + id_offset)


def _boundary_pred_to_merge_affinity(pred_aff_2hw: np.ndarray) -> np.ndarray:
    """GT affinity_2d: 1 on boundaries; waterz expects merge aff (high = same cell)."""
    a = np.clip(np.asarray(pred_aff_2hw, dtype=np.float32), 0.0, 1.0)
    return 1.0 - a


def _interior_mask_from_mean_affinity(
    mean_affs: np.ndarray,
    *,
    mode: str,
    fixed_thr: float,
    quantile_q: float,
) -> np.ndarray:
    mean_affs = np.asarray(mean_affs, dtype=np.float64)
    mode = (mode or "otsu").lower().strip()
    n_pix = mean_affs.size

    if mode == "fixed":
        return mean_affs > float(fixed_thr)

    if mode == "legacy":
        return mean_affs > 0.5

    if mode == "quantile":
        q = float(np.clip(quantile_q, 0.0, 0.99))
        t = float(np.quantile(mean_affs, q))
        return mean_affs > t

    try:
        t = float(threshold_otsu(mean_affs))
    except (ValueError, RuntimeError):
        t = float(np.median(mean_affs))

    mask = mean_affs > t
    frac = float(mask.sum()) / float(max(1, n_pix))
    if frac < 0.02 or frac > 0.98:
        t2 = float(np.quantile(mean_affs, 0.35))
        mask = mean_affs > t2
        frac2 = float(mask.sum()) / float(max(1, n_pix))
        if frac2 < 0.02 or frac2 > 0.98:
            t3 = float(np.median(mean_affs))
            mask = mean_affs >= t3
    return mask


def _watershed_from_affinities(
    affs: np.ndarray,
    *,
    id_offset: int = 0,
    min_seed_distance: int = 48,
    interior_mode: str = "otsu",
    interior_fixed_thr: float = 0.35,
    interior_quantile: float = 0.40,
    interior_channel_indices: tuple[int, ...] = (1, 2),
    progress_callback=None,
    progress_total: int = 6,
    label_prefix: str = "Everything",
) -> tuple[np.ndarray, int]:
    if affs.ndim == 4 and affs.shape[1] == 1:
        affs = affs[:, 0, :, :]
    channel_indices = tuple(int(idx) for idx in interior_channel_indices)
    if not channel_indices:
        raise ValueError("interior_channel_indices must not be empty.")
    _report_progress(progress_callback, 0, progress_total, f"{label_prefix}: watershed computing mean affinity")
    mean_affs = np.mean(
        [affs[idx].astype(np.float64) for idx in channel_indices],
        axis=0,
    )
    _report_progress(progress_callback, 1, progress_total, f"{label_prefix}: watershed building interior mask")
    interior_mask = _interior_mask_from_mean_affinity(
        mean_affs,
        mode=interior_mode,
        fixed_thr=interior_fixed_thr,
        quantile_q=interior_quantile,
    )
    _report_progress(progress_callback, 2, progress_total, f"{label_prefix}: watershed distance transform")
    boundary_distances = distance_transform_edt(interior_mask)
    return _watershed_from_boundary_distance(
        boundary_distances,
        interior_mask,
        id_offset=id_offset,
        min_seed_distance=min_seed_distance,
        progress_callback=progress_callback,
        progress_total=progress_total,
        label_prefix=label_prefix,
    )


def segmentation_from_predicted_affinity(
    pred_aff_2hw: np.ndarray,
    *,
    waterz_threshold: float = 0.85,
    min_seed_distance: int = 48,
    use_waterz_agglomerate: bool = True,
    interior_mode: str = "otsu",
    interior_fixed_thr: float = 0.35,
    interior_quantile: float = 0.40,
    invert_boundary_to_merge: bool = True,
    progress_callback=None,
) -> np.ndarray:
    """
    pred_aff_2hw: (2, H, W) in [0,1], channels like affinity_2d (high on boundaries).
    Stacks fake z + affx + affy → watershed fragments → optional waterz merge.
    """
    global _waterz_agglomerate_fail_logged

    pred_aff_2hw = np.asarray(pred_aff_2hw, dtype=np.float32)
    if invert_boundary_to_merge:
        pred_aff_2hw = _boundary_pred_to_merge_affinity(pred_aff_2hw)
    z0 = np.zeros_like(pred_aff_2hw[0])
    ws_affs = np.stack([z0, pred_aff_2hw[0], pred_aff_2hw[1]], axis=0)
    ws_affs = np.expand_dims(ws_affs, axis=1)

    thresholds, total_steps = _segmentation_total_steps(use_waterz_agglomerate, waterz_threshold)
    fragments, _n = _watershed_from_affinities(
        ws_affs,
        id_offset=0,
        min_seed_distance=min_seed_distance,
        interior_mode=interior_mode,
        interior_fixed_thr=interior_fixed_thr,
        interior_quantile=interior_quantile,
        progress_callback=progress_callback,
        progress_total=6,
        label_prefix="Everything",
    )

    if not use_waterz_agglomerate or waterz is None:
        _report_progress(progress_callback, total_steps, total_steps, "Everything: watershed done")
        return fragments.astype(np.int64)

    affs_f = ws_affs.astype(np.float32)

    def _agglomerate_run(*, force_rebuild: bool):
        gen = waterz.agglomerate(
            affs=affs_f,
            fragments=fragments,
            thresholds=thresholds,
            force_rebuild=force_rebuild,
        )
        segmentation = None
        for idx, seg in enumerate(gen, start=1):
            threshold = thresholds[min(idx - 1, len(thresholds) - 1)]
            _report_progress(
                progress_callback,
                6 + idx,
                total_steps,
                f"Everything: waterz threshold {threshold:.2f} ({idx}/{len(thresholds)})",
            )
            segmentation = seg
        if segmentation is None:
            return fragments.astype(np.int64)
        return segmentation.astype(np.int64)

    def _log_fail(exc: BaseException) -> None:
        global _waterz_agglomerate_fail_logged
        if not _waterz_agglomerate_fail_logged:
            _waterz_agglomerate_fail_logged = True
            msg = (
                f"waterz.agglomerate failed ({type(exc).__name__}: {exc}); "
                "using watershed fragments only. Install a working waterz "
                "(e.g. pip install git+https://github.com/funkey/waterz.git) for merging. "
                "If you see 'undefined symbol' / mergeUntil, remove ~/.cache/witty and retry, "
                "or reinstall waterz so the witty JIT matches the package."
            )
            logger.warning(msg)

    try:
        _report_progress(progress_callback, 6, total_steps, "Everything: running waterz agglomeration")
        return _agglomerate_run(force_rebuild=False)
    except ImportError as exc:
        err = str(exc).lower()
        if "undefined symbol" in err or "mergeuntil" in err:
            try:
                logger.info(
                    "waterz: witty JIT cache looks stale (undefined symbol); "
                    "rebuilding with force_rebuild=True."
                )
                _report_progress(progress_callback, 6, total_steps, "Everything: rebuilding waterz cache")
                return _agglomerate_run(force_rebuild=True)
            except Exception as exc2:
                _log_fail(exc2)
                return fragments.astype(np.int64)
        _log_fail(exc)
        return fragments.astype(np.int64)
    finally:
        _report_progress(progress_callback, total_steps, total_steps, "Everything: segmentation done")


def segmentation_from_predicted_affinity_volume(
    pred_aff_3zyx: np.ndarray,
    *,
    waterz_threshold: float = 0.85,
    min_seed_distance: int = 48,
    use_waterz_agglomerate: bool = True,
    interior_mode: str = "otsu",
    interior_fixed_thr: float = 0.35,
    interior_quantile: float = 0.40,
    invert_boundary_to_merge: bool = True,
    progress_callback=None,
) -> np.ndarray:
    """
    pred_aff_3zyx: (3, Z, H, W) in [0,1], channels ordered as z/y/x
    boundary affinities. Runs true 3D watershed plus optional waterz merge.
    """
    global _waterz_agglomerate_fail_logged

    pred_aff_3zyx = np.asarray(pred_aff_3zyx, dtype=np.float32)
    if pred_aff_3zyx.ndim != 4 or pred_aff_3zyx.shape[0] != 3:
        raise ValueError("pred_aff_3zyx must have shape (3, Z, H, W).")
    if invert_boundary_to_merge:
        pred_aff_3zyx = _boundary_pred_to_merge_affinity(pred_aff_3zyx)

    thresholds, total_steps = _segmentation_total_steps(use_waterz_agglomerate, waterz_threshold)
    fragments, _n = _watershed_from_affinities(
        pred_aff_3zyx,
        id_offset=0,
        min_seed_distance=min_seed_distance,
        interior_mode=interior_mode,
        interior_fixed_thr=interior_fixed_thr,
        interior_quantile=interior_quantile,
        interior_channel_indices=(0, 1, 2),
        progress_callback=progress_callback,
        progress_total=6,
        label_prefix="Everything-3D",
    )

    if not use_waterz_agglomerate or waterz is None:
        _report_progress(progress_callback, total_steps, total_steps, "Everything-3D: watershed done")
        return fragments.astype(np.int64)

    affs_f = pred_aff_3zyx.astype(np.float32)

    def _agglomerate_run(*, force_rebuild: bool):
        gen = waterz.agglomerate(
            affs=affs_f,
            fragments=fragments,
            thresholds=thresholds,
            force_rebuild=force_rebuild,
        )
        segmentation = None
        for idx, seg in enumerate(gen, start=1):
            threshold = thresholds[min(idx - 1, len(thresholds) - 1)]
            _report_progress(
                progress_callback,
                6 + idx,
                total_steps,
                f"Everything-3D: waterz threshold {threshold:.2f} ({idx}/{len(thresholds)})",
            )
            segmentation = seg
        if segmentation is None:
            return fragments.astype(np.int64)
        return segmentation.astype(np.int64)

    def _log_fail(exc: BaseException) -> None:
        global _waterz_agglomerate_fail_logged
        if not _waterz_agglomerate_fail_logged:
            _waterz_agglomerate_fail_logged = True
            msg = (
                f"waterz.agglomerate failed ({type(exc).__name__}: {exc}); "
                "using watershed fragments only. Install a working waterz "
                "(e.g. pip install git+https://github.com/funkey/waterz.git) for merging. "
                "If you see 'undefined symbol' / mergeUntil, remove ~/.cache/witty and retry, "
                "or reinstall waterz so the witty JIT matches the package."
            )
            logger.warning(msg)

    try:
        _report_progress(progress_callback, 6, total_steps, "Everything-3D: running waterz agglomeration")
        return _agglomerate_run(force_rebuild=False)
    except ImportError as exc:
        err = str(exc).lower()
        if "undefined symbol" in err or "mergeuntil" in err:
            try:
                logger.info(
                    "waterz: witty JIT cache looks stale (undefined symbol); "
                    "rebuilding with force_rebuild=True."
                )
                _report_progress(progress_callback, 6, total_steps, "Everything-3D: rebuilding waterz cache")
                return _agglomerate_run(force_rebuild=True)
            except Exception as exc2:
                _log_fail(exc2)
                return fragments.astype(np.int64)
        _log_fail(exc)
        return fragments.astype(np.int64)
    except Exception as exc:
        _log_fail(exc)
        return fragments.astype(np.int64)
    finally:
        _report_progress(progress_callback, total_steps, total_steps, "Everything-3D: segmentation done")
