"""
Online fine-tuning for segEM2d mask head with AGEM-style gradient projection.

References: ref/train_segEM2d_plus.py (losses), ref/train_segEM2d_CL_avalanche.py (AGEM idea).
"""

from __future__ import annotations

import contextlib
import json
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from napari_UniSPAC.checkpoints import resolve_checkpoint_reference


def _soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Batched soft Dice loss (minimize 1 - dice)."""
    p = prob.view(prob.shape[0], -1)
    t = target.view(target.shape[0], -1)
    inter = (p * t).sum(dim=1)
    denom = p.sum(dim=1) + t.sum(dim=1) + eps
    dice = (2.0 * inter + eps) / denom
    return (1.0 - dice).mean()


def _weighted_sample_mean(values: torch.Tensor, sample_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    values = values.reshape(-1)
    sample_weight = sample_weight.reshape(-1).to(device=values.device, dtype=values.dtype)
    denom = sample_weight.sum().clamp_min(float(eps))
    return (values * sample_weight).sum() / denom


def _binary_cross_entropy_per_sample(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return loss.view(loss.shape[0], -1).mean(dim=1)


def _soft_dice_loss_per_sample(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = prob.view(prob.shape[0], -1)
    t = target.view(target.shape[0], -1)
    inter = (p * t).sum(dim=1)
    denom = p.sum(dim=1) + t.sum(dim=1) + eps
    dice = (2.0 * inter + eps) / denom
    return 1.0 - dice


def _foreground_recall_loss_per_sample(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = prob.view(prob.shape[0], -1)
    t = target.view(target.shape[0], -1)
    positive_mass = t.sum(dim=1).clamp_min(float(eps))
    recall = (p * t).sum(dim=1) / positive_mass
    return 1.0 - recall


def _weighted_foreground_recall_loss_per_sample(
    prob: torch.Tensor,
    target: torch.Tensor,
    foreground_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    p = prob.view(prob.shape[0], -1)
    t = target.view(target.shape[0], -1)
    w = foreground_weight.view(foreground_weight.shape[0], -1).to(device=prob.device, dtype=prob.dtype)
    positive_weight = (t * w).sum(dim=1).clamp_min(float(eps))
    recall = (p * t * w).sum(dim=1) / positive_weight
    return 1.0 - recall


def _target_mask_stats(mask_2d: np.ndarray) -> dict[str, float]:
    mask_2d = np.asarray(mask_2d, dtype=bool)
    ys, xs = np.where(mask_2d)
    if ys.size == 0:
        return {
            "target_area": 0.0,
            "target_bbox_h": 0.0,
            "target_bbox_w": 0.0,
            "target_aspect": 1.0,
            "target_fill_ratio": 1.0,
        }
    bbox_h = int(ys.max()) - int(ys.min()) + 1
    bbox_w = int(xs.max()) - int(xs.min()) + 1
    area = int(mask_2d.sum())
    bbox_area = max(1, bbox_h * bbox_w)
    aspect = float(max(bbox_h, bbox_w) / max(1, min(bbox_h, bbox_w)))
    fill_ratio = float(area / float(bbox_area))
    return {
        "target_area": float(area),
        "target_bbox_h": float(bbox_h),
        "target_bbox_w": float(bbox_w),
        "target_aspect": float(aspect),
        "target_fill_ratio": float(fill_ratio),
    }


def _gaussian_point_map(
    points_xy: Sequence[Sequence[int]],
    point_labels: Sequence[int],
    h: int,
    w: int,
    *,
    theta: float,
) -> np.ndarray:
    if points_xy is None or len(points_xy) == 0:
        return np.ones((h, w), dtype=np.float32)

    total = np.zeros((h, w), dtype=np.float32)
    seen = set()
    inv_two_theta = 0.5 / float(theta)
    radius = int(max(48.0, min(h, w, 8.0 * np.sqrt(float(theta)))))

    for n, (x_pos, y_pos) in enumerate(points_xy):
        key = (int(x_pos), int(y_pos))
        if key in seen:
            continue
        seen.add(key)
        xf, yf = float(x_pos), float(y_pos)
        y0 = max(0, int(np.floor(yf)) - radius)
        y1 = min(h, int(np.ceil(yf)) + radius + 1)
        x0 = max(0, int(np.floor(xf)) - radius)
        x1 = min(w, int(np.ceil(xf)) + radius + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        ys = np.arange(y0, y1, dtype=np.float32)
        xs = np.arange(x0, x1, dtype=np.float32)
        yg, xg = np.meshgrid(ys, xs, indexing="ij")
        g = np.exp(-(((xg - xf) ** 2 + (yg - yf) ** 2) * inv_two_theta))
        peak = float(np.max(g))
        if peak > 0.0:
            g *= 1.0 / peak
        total[y0:y1, x0:x1] += g * (int(point_labels[n]) * 2 - 1)

    if point_labels is not None and len(point_labels) and int(np.max(point_labels)) == 0:
        total = total * 2 + 1
    return total.astype(np.float32, copy=False)


def _sample_one_click_prompt_from_mask(
    target_bool: np.ndarray,
    *,
    rng: np.random.Generator,
    point_thre: float = 0.2,
    max_candidate_pool: int = 2048,
    center_bias: float = 0.85,
    strategy: str = "mixed",
) -> list[int] | None:
    target_bool = np.asarray(target_bool, dtype=bool)
    ys, xs = np.where(target_bool)
    if ys.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = target_bool[y0:y1, x0:x1]
    padded = np.pad(crop.astype(np.uint8), 1, mode="constant", constant_values=0)
    dist = distance_transform_edt(padded)[1:-1, 1:-1]
    max_depth = float(dist.max())

    if max_depth > 0:
        d_min = max(1.0, max_depth * float(point_thre))
        cand = (dist >= d_min) & crop
        if not np.any(cand):
            cand = (dist >= 1.0) & crop
        if not np.any(cand):
            cand = crop
    else:
        cand = crop

    yy, xx = np.where(cand)
    if yy.size == 0:
        return None
    cand_yx = np.stack([yy + y0, xx + x0], axis=1).astype(np.int64)
    if cand_yx.shape[0] > int(max_candidate_pool):
        keep = rng.choice(cand_yx.shape[0], size=int(max_candidate_pool), replace=False)
        cand_yx = cand_yx[keep]

    strategy = str(strategy)
    if strategy == "deep" or (strategy == "mixed" and max_depth > 0 and float(rng.random()) < float(center_bias)):
        local_y = cand_yx[:, 0] - y0
        local_x = cand_yx[:, 1] - x0
        pick = int(np.argmax(dist[local_y, local_x]))
    elif strategy == "far":
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        d2 = (cand_yx[:, 0].astype(np.float32) - cy) ** 2 + (cand_yx[:, 1].astype(np.float32) - cx) ** 2
        pick = int(np.argmax(d2))
    elif strategy == "axis_far":
        axis = int(rng.integers(0, 2))
        side = int(rng.integers(0, 2))
        coord = cand_yx[:, axis]
        pick = int(np.argmin(coord) if side == 0 else np.argmax(coord))
    else:
        pick = int(rng.integers(0, cand_yx.shape[0]))
    y_pos, x_pos = int(cand_yx[pick, 0]), int(cand_yx[pick, 1])
    return [x_pos, y_pos]


def _far_foreground_weight_map(
    target_bool: np.ndarray,
    point_xy: Sequence[int],
    *,
    far_boost: float,
) -> np.ndarray:
    target_bool = np.asarray(target_bool, dtype=bool)
    h, w = target_bool.shape
    weight = np.ones((h, w), dtype=np.float32)
    if not np.any(target_bool) or float(far_boost) <= 0:
        return weight

    x_pos = float(point_xy[0])
    y_pos = float(point_xy[1])
    yy, xx = np.where(target_bool)
    d = np.sqrt((xx.astype(np.float32) - x_pos) ** 2 + (yy.astype(np.float32) - y_pos) ** 2)
    max_d = float(d.max())
    if max_d <= 1e-6:
        return weight
    weight[target_bool] = 1.0 + float(far_boost) * (d / max_d).astype(np.float32)
    return weight


def _build_synthetic_one_click_point_map(
    sample: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    theta: float,
    point_thre: float,
    max_candidate_pool: int,
    center_bias: float,
    strategy: str,
    far_foreground_boost: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    target = np.asarray(sample["target"], dtype=np.float32)
    _, _, h, w = target.shape
    label_id = int(sample.get("label_id", 1))
    labels = sample.get("labels")
    if labels is not None and np.any(np.asarray(labels)[0, 0] == label_id):
        target_bool = np.asarray(labels)[0, 0] == label_id
    else:
        target_bool = target[0, 0] > 0.5
    point = _sample_one_click_prompt_from_mask(
        target_bool,
        rng=rng,
        point_thre=point_thre,
        max_candidate_pool=max_candidate_pool,
        center_bias=center_bias,
        strategy=strategy,
    )
    if point is None:
        raise ValueError("Could not synthesize a one-click prompt for an empty target mask.")
    point_map = _gaussian_point_map([point], [1], h, w, theta=theta)
    far_weight = _far_foreground_weight_map(
        target_bool,
        point,
        far_boost=far_foreground_boost,
    )
    return (
        point_map.reshape(1, 1, h, w).astype(np.float32, copy=False),
        far_weight.reshape(1, 1, h, w).astype(np.float32, copy=False),
        1,
    )


def _augment_online_sample(
    sample: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    enable_flip: bool,
) -> dict[str, np.ndarray]:
    out = dict(sample)
    if not enable_flip:
        return out

    flip_y = bool(rng.random() < 0.5)
    flip_x = bool(rng.random() < 0.5)
    for key in ("raw", "target", "labels"):
        if key not in out:
            continue
        arr = np.asarray(out[key])
        if flip_y:
            arr = np.flip(arr, axis=-2)
        if flip_x:
            arr = np.flip(arr, axis=-1)
        out[key] = arr.copy()
    return out


def _materialize_online_batch_samples(
    work_samples: list[dict[str, np.ndarray]],
    batch_idx: list[int],
    *,
    rng: np.random.Generator,
    augment_flip: bool,
    prompt_theta: float,
    prompt_point_thre: float,
    prompt_max_candidate_pool: int,
    prompt_center_bias: float,
    prompt_variants_per_sample: int,
    far_foreground_boost: float,
) -> tuple[list[dict[str, np.ndarray]], list[int]]:
    batch_samples: list[dict[str, np.ndarray]] = []
    source_indices: list[int] = []
    strategies = ("deep", "random", "far", "axis_far")
    for i in batch_idx:
        s = _augment_online_sample(work_samples[i], rng=rng, enable_flip=augment_flip)
        n_variants = max(1, int(prompt_variants_per_sample))
        for variant_i in range(n_variants):
            if n_variants == 1:
                strategy = str(rng.choice(strategies))
            elif variant_i < len(strategies):
                strategy = strategies[variant_i]
            else:
                strategy = "mixed"
            point_map, far_weight, n_pos = _build_synthetic_one_click_point_map(
                s,
                rng=rng,
                theta=prompt_theta,
                point_thre=prompt_point_thre,
                max_candidate_pool=prompt_max_candidate_pool,
                center_bias=prompt_center_bias,
                strategy=strategy,
                far_foreground_boost=far_foreground_boost,
            )
            ss = dict(s)
            ss["point_map"] = point_map
            ss["far_foreground_weight"] = far_weight
            ss["num_positive_points"] = int(n_pos)
            ss["num_negative_points"] = 0
            ss["prompt_strategy"] = strategy
            batch_samples.append(ss)
            source_indices.append(i)
    return batch_samples, source_indices


def _online_sample_weight(
    sample: dict[str, np.ndarray | float | int],
    *,
    hard_example_loss_bonus: float,
) -> float:
    target = np.asarray(sample["target"], dtype=np.float32)
    stats = _target_mask_stats(target[0, 0] > 0.5)
    aspect = float(stats["target_aspect"])
    fill_ratio = float(stats["target_fill_ratio"])
    elongation_score = float(np.clip((aspect - 1.0) / max(1.0, aspect), 0.0, 1.0))
    thinness_score = float(np.clip(1.0 - fill_ratio, 0.0, 1.0))
    n_pos = max(1, int(sample.get("num_positive_points", 1)))
    sparse_prompt_score = float(np.clip(1.0 / float(n_pos), 0.0, 1.0))
    weight = 1.0 + float(hard_example_loss_bonus) * (
        0.55 * elongation_score + 0.30 * thinness_score + 0.15 * sparse_prompt_score
    )
    return float(max(weight, 1.0))


def _mask_head_trainable_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [p for p in model.mask_head.parameters() if p.requires_grad]


def _clone_grads(params: Sequence[torch.nn.Parameter]) -> list[torch.Tensor]:
    out = []
    for p in params:
        g = p.grad
        if g is None:
            out.append(torch.zeros_like(p))
        else:
            out.append(g.detach().clone())
    return out


def _zero_grad_params(params: Sequence[torch.nn.Parameter]) -> None:
    for p in params:
        if p.grad is not None:
            p.grad.detach_()
            p.grad.zero_()


def _agem_project_gradient(
    grad_current: list[torch.Tensor],
    grad_memory: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Project grad_current so it does not increase loss on the memory batch (AGEM)."""
    dot = sum((gc * gm).sum() for gc, gm in zip(grad_current, grad_memory))
    norm_sq = sum((gm * gm).sum() for gm in grad_memory)
    if float(norm_sq.item()) < 1e-12:
        return grad_current
    if float(dot.item()) >= 0.0:
        return grad_current
    scale = dot / norm_sq
    return [gc - scale * gm for gc, gm in zip(grad_current, grad_memory)]


def _assign_grads(params: Sequence[torch.nn.Parameter], grads: list[torch.Tensor]) -> None:
    for p, g in zip(params, grads):
        p.grad = g


def patch_sample_for_online_memory(
    sample: dict[str, np.ndarray],
    *,
    max_side: int = 448,
    margin: int = 128,
    spatial_align: int = 8,
    adaptive_margin: bool = True,
) -> dict[str, np.ndarray]:
    """
    Crop around foreground mask and downscale large patches so teacher + mask head fit in VRAM.

    Full-slice training (e.g. 1064²) easily OOMs on 24GB when the batch runs ``forward_prompt``.
    """
    raw = np.asarray(sample["raw"], dtype=np.float32)
    tgt = np.asarray(sample["target"], dtype=np.float32)
    labels = np.asarray(sample.get("labels", tgt), dtype=np.int32)
    if raw.shape != tgt.shape or labels.shape != tgt.shape:
        raise ValueError("raw, labels, target must share shape")
    _, _, h, w = raw.shape
    t2d = tgt[0, 0]
    ys, xs = np.where(t2d > 0.5)
    extra = {k: v for k, v in sample.items() if k not in ("raw", "point_map", "target", "labels")}

    if len(ys) == 0:
        return {"raw": raw.copy(), "target": tgt.copy(), "labels": labels.copy(), **extra}

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    eff_margin = int(margin)
    if adaptive_margin:
        stats = _target_mask_stats(t2d > 0.5)
        aspect = float(stats["target_aspect"])
        fill_ratio = float(stats["target_fill_ratio"])
        aspect_bonus = np.clip((aspect - 1.0) / 2.5, 0.0, 1.0)
        thin_bonus = np.clip(1.0 - fill_ratio, 0.0, 1.0)
        scale = 1.0 + 0.45 * float(aspect_bonus) + 0.20 * float(thin_bonus)
        eff_margin = int(round(float(margin) * scale))

    y0 = max(0, y0 - eff_margin)
    x0 = max(0, x0 - eff_margin)
    y1 = min(h, y1 + eff_margin)
    x1 = min(w, x1 + eff_margin)

    raw_c = raw[:, :, y0:y1, x0:x1].copy()
    tgt_c = tgt[:, :, y0:y1, x0:x1].copy()
    labels_c = labels[:, :, y0:y1, x0:x1].copy()

    ch, cw = int(raw_c.shape[-2]), int(raw_c.shape[-1])
    m = max(ch, cw)
    al = max(1, int(spatial_align))

    def _align_up(x: int) -> int:
        return int((int(x) + al - 1) // al * al)

    if m > int(max_side):
        scale = float(max_side) / float(m)
        nh = max(al, _align_up(ch * scale))
        nw = max(al, _align_up(cw * scale))
        nh = min(nh, int(max_side))
        nw = min(nw, int(max_side))
    else:
        nh = max(al, _align_up(ch))
        nw = max(al, _align_up(cw))

    tr = torch.from_numpy(raw_c)
    tt = torch.from_numpy(tgt_c)
    tl = torch.from_numpy(labels_c.astype(np.float32))
    if nh != ch or nw != cw:
        tr = F.interpolate(tr, size=(nh, nw), mode="bilinear", align_corners=False)
        tt = F.interpolate(tt, size=(nh, nw), mode="nearest")
        tl = F.interpolate(tl, size=(nh, nw), mode="nearest")

    return {
        "raw": tr.numpy().astype(np.float32),
        "target": tt.numpy().astype(np.float32),
        "labels": tl.numpy().astype(np.int32),
        **extra,
    }


def _stack_samples_padded_to_batch(
    work_samples: list[dict[str, np.ndarray]],
    batch_idx: list[int],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable (H,W) patches to the batch max so they can be stacked on batch dim."""
    if not batch_idx:
        raise ValueError("empty batch_idx")

    def _pad_stack(key: str) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        max_h = 0
        max_w = 0
        for i in batch_idx:
            arr = np.asarray(work_samples[i][key], dtype=np.float32)
            _, _, h, w = arr.shape
            max_h = max(max_h, int(h))
            max_w = max(max_w, int(w))
        for i in batch_idx:
            arr = np.asarray(work_samples[i][key], dtype=np.float32)
            t = torch.from_numpy(arr).to(device=device, dtype=dtype)
            _, _, h, w = t.shape
            pad_right = max_w - int(w)
            pad_bottom = max_h - int(h)
            if pad_right > 0 or pad_bottom > 0:
                t = F.pad(t, (0, pad_right, 0, pad_bottom), mode="constant", value=0.0)
            pieces.append(t)
        return torch.cat(pieces, dim=0)

    raw_b = _pad_stack("raw")
    pm_b = _pad_stack("point_map")
    tgt_b = _pad_stack("target")
    far_w_b = _pad_stack("far_foreground_weight")
    return raw_b, pm_b, tgt_b, far_w_b


def _sample_weights_for_batch(
    work_samples: list[dict[str, np.ndarray]],
    batch_idx: list[int],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    weights = [float(work_samples[i].get("sample_weight", 1.0)) for i in batch_idx]
    return torch.as_tensor(weights, device=device, dtype=dtype)


def train_mask_head_online(
    model: torch.nn.Module,
    flat_samples: list[dict[str, np.ndarray]],
    *,
    device: torch.device | str,
    epochs: int = 32,
    batch_size: int = 2,
    memory_batch_size: int = 2,
    learning_rate: float = 1.2e-4,
    weight_bce: float = 1.0,
    weight_dice: float = 1.0,
    weight_recall: float = 0.35,
    weight_far_recall: float = 0.60,
    hard_example_loss_bonus: float = 0.40,
    grad_clip_norm: float = 1.0,
    seed: int = 1998,
    progress_callback: Callable[[int, int, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_train_side: int = 448,
    crop_margin: int = 128,
    prompt_theta: float = 30.0,
    prompt_point_thre: float = 0.2,
    prompt_max_candidate_pool: int = 2048,
    prompt_center_bias: float = 0.85,
    prompt_variants_per_sample: int = 4,
    far_foreground_boost: float = 2.0,
    augment_flip: bool = True,
    use_amp: bool = True,
) -> dict[str, Any]:
    """
    Fine-tune only ``model.mask_head``. Teacher (``model_affinity``) stays frozen.

    Each sample dict must have float32 arrays:
    ``raw`` (1,1,H,W), ``target`` (1,1,H,W) in {0,1}, and optional ``labels``.
    One-click prompts are synthesized from the target mask during training.
    """
    device = torch.device(device)
    use_amp = bool(use_amp) and device.type == "cuda"

    @contextlib.contextmanager
    def _autocast_maybe():
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                yield
        else:
            yield
    rng = random.Random(int(seed))
    np_rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if len(flat_samples) < 1:
        raise ValueError("No training samples for online learning.")

    work_samples = [
        patch_sample_for_online_memory(
            {
                **s,
                "sample_weight": _online_sample_weight(s, hard_example_loss_bonus=float(hard_example_loss_bonus)),
                **_target_mask_stats(np.asarray(s["target"], dtype=np.float32)[0, 0] > 0.5),
            },
            max_side=int(max_train_side),
            margin=int(crop_margin),
            adaptive_margin=True,
        )
        for s in flat_samples
    ]

    params = _mask_head_trainable_params(model)
    if not params:
        raise ValueError("mask_head has no trainable parameters.")

    optimizer = torch.optim.AdamW(params, lr=float(learning_rate), weight_decay=0.02)
    model.train()

    n = len(work_samples)
    indices = list(range(n))
    patch_hw = [
        (int(work_samples[i]["raw"].shape[-2]), int(work_samples[i]["raw"].shape[-1])) for i in range(n)
    ]
    max_h = max(h for h, _w in patch_hw) if patch_hw else 0
    max_w = max(w for _h, w in patch_hw) if patch_hw else 0

    last_loss = float("nan")
    last_epoch_losses: list[float] = []
    total_steps = max(1, int(epochs) * max(1, (n + batch_size - 1) // batch_size))
    step_i = 0

    for ep in range(int(epochs)):
        rng.shuffle(indices)
        ep_losses: list[float] = []

        for start in range(0, n, int(batch_size)):
            batch_idx = indices[start : start + int(batch_size)]
            if not batch_idx:
                continue

            batch_samples, batch_source_idx = _materialize_online_batch_samples(
                work_samples,
                batch_idx,
                rng=np_rng,
                augment_flip=bool(augment_flip),
                prompt_theta=float(prompt_theta),
                prompt_point_thre=float(prompt_point_thre),
                prompt_max_candidate_pool=int(prompt_max_candidate_pool),
                prompt_center_bias=float(prompt_center_bias),
                prompt_variants_per_sample=int(prompt_variants_per_sample),
                far_foreground_boost=float(far_foreground_boost),
            )
            raw_b, pm_b, tgt_b, far_w_b = _stack_samples_padded_to_batch(
                batch_samples, list(range(len(batch_samples))), device=device, dtype=torch.float32
            )
            sample_w_b = _sample_weights_for_batch(work_samples, batch_source_idx, device=device, dtype=torch.float32)

            # --- current batch loss & grads ---
            optimizer.zero_grad(set_to_none=True)
            with _autocast_maybe():
                logits, _teacher = model.forward_prompt(raw_b, pm_b)
                prob = torch.sigmoid(logits)
                bce = _weighted_sample_mean(_binary_cross_entropy_per_sample(logits, tgt_b), sample_w_b)
                dice = _weighted_sample_mean(_soft_dice_loss_per_sample(prob, tgt_b), sample_w_b)
                recall = _weighted_sample_mean(_foreground_recall_loss_per_sample(prob, tgt_b), sample_w_b)
                far_recall = _weighted_sample_mean(
                    _weighted_foreground_recall_loss_per_sample(prob, tgt_b, far_w_b),
                    sample_w_b,
                )
                loss_c = weight_bce * bce + weight_dice * dice + weight_recall * recall + weight_far_recall * far_recall
            loss_c.backward()
            grad_c = _clone_grads(params)
            optimizer.zero_grad(set_to_none=True)

            # --- memory batch (AGEM); skip if not enough other samples ---
            mem_idx_pool = [i for i in range(n) if i not in set(batch_idx)]
            if mem_idx_pool and int(memory_batch_size) > 0:
                take = min(int(memory_batch_size), len(mem_idx_pool))
                mem_idx = rng.sample(mem_idx_pool, k=take)
                mem_samples, mem_source_idx = _materialize_online_batch_samples(
                    work_samples,
                    mem_idx,
                    rng=np_rng,
                    augment_flip=bool(augment_flip),
                    prompt_theta=float(prompt_theta),
                    prompt_point_thre=float(prompt_point_thre),
                    prompt_max_candidate_pool=int(prompt_max_candidate_pool),
                    prompt_center_bias=float(prompt_center_bias),
                    prompt_variants_per_sample=int(prompt_variants_per_sample),
                    far_foreground_boost=float(far_foreground_boost),
                )
                raw_m, pm_m, tgt_m, far_w_m = _stack_samples_padded_to_batch(
                    mem_samples, list(range(len(mem_samples))), device=device, dtype=torch.float32
                )
                sample_w_m = _sample_weights_for_batch(work_samples, mem_source_idx, device=device, dtype=torch.float32)

                with _autocast_maybe():
                    logits_m, _ = model.forward_prompt(raw_m, pm_m)
                    prob_m = torch.sigmoid(logits_m)
                    bce_m = _weighted_sample_mean(_binary_cross_entropy_per_sample(logits_m, tgt_m), sample_w_m)
                    dice_m = _weighted_sample_mean(_soft_dice_loss_per_sample(prob_m, tgt_m), sample_w_m)
                    recall_m = _weighted_sample_mean(_foreground_recall_loss_per_sample(prob_m, tgt_m), sample_w_m)
                    far_recall_m = _weighted_sample_mean(
                        _weighted_foreground_recall_loss_per_sample(prob_m, tgt_m, far_w_m),
                        sample_w_m,
                    )
                    loss_m = (
                        weight_bce * bce_m
                        + weight_dice * dice_m
                        + weight_recall * recall_m
                        + weight_far_recall * far_recall_m
                    )
                loss_m.backward()
                grad_m = _clone_grads(params)
                optimizer.zero_grad(set_to_none=True)

                grad_p = _agem_project_gradient(grad_c, grad_m)
            else:
                grad_p = grad_c

            _assign_grads(params, grad_p)
            if float(grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(params, float(grad_clip_norm))
            optimizer.step()

            last_loss = float(loss_c.detach().cpu().item())
            ep_losses.append(last_loss)
            if progress_callback is not None:
                progress_callback(step_i, total_steps, last_loss)
            step_i += 1
            if cancel_check is not None and cancel_check():
                break
        last_epoch_losses = ep_losses
        if cancel_check is not None and cancel_check():
            break

    model.eval()
    return {
        "final_loss": last_loss,
        "mean_last_epoch_loss": float(np.mean(last_epoch_losses)) if last_epoch_losses else last_loss,
        "num_samples": n,
        "epochs": int(epochs),
        "max_train_side": int(max_train_side),
        "crop_margin": int(crop_margin),
        "prompt_theta": float(prompt_theta),
        "prompt_point_thre": float(prompt_point_thre),
        "prompt_center_bias": float(prompt_center_bias),
        "prompt_variants_per_sample": int(prompt_variants_per_sample),
        "far_foreground_boost": float(far_foreground_boost),
        "augment_flip": bool(augment_flip),
        "weight_recall": float(weight_recall),
        "weight_far_recall": float(weight_far_recall),
        "hard_example_loss_bonus": float(hard_example_loss_bonus),
        "sample_weight_min": float(min(float(s.get("sample_weight", 1.0)) for s in work_samples)),
        "sample_weight_max": float(max(float(s.get("sample_weight", 1.0)) for s in work_samples)),
        "patch_max_h": int(max_h),
        "patch_max_w": int(max_w),
        "amp_fp16": bool(use_amp),
    }


def save_online_mask_head_checkpoint(
    *,
    destination_path: Path,
    base_checkpoint_path: Path,
    model: torch.nn.Module,
    manifest: dict[str, Any],
) -> None:
    """Save a segEM2d bundle compatible with ``segEM2d.load_from_checkpoint``."""
    destination_path = Path(destination_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    base_checkpoint_path = Path(base_checkpoint_path)

    base = torch.load(base_checkpoint_path, map_location="cpu")
    if not isinstance(base, dict):
        raise ValueError("Base 2D checkpoint must be a dict with backbone metadata.")

    backbone_ref = base.get("backbone_checkpoint") or (base.get("config") or {}).get("backbone_checkpoint")
    backbone_config = base.get("backbone_config") or (base.get("config") or {}).get("backbone_config") or getattr(
        model, "backbone_config", {}
    )
    config = dict(base.get("config") or {})
    for key in ("mask_width", "use_teacher_lsd", "use_prompt_guidance_prior", "prompt_guidance_iters"):
        if key in config:
            continue
        if hasattr(model, key):
            try:
                config[key] = getattr(model, key)
            except Exception:
                pass

    # Keep pointing at the original resolved teacher/backbone checkpoint chosen by the user.
    # Do not duplicate the ACRLSD checkpoint into each online-learning output folder.
    resolved_backbone = resolve_checkpoint_reference(
        backbone_ref,
        label="segEM2d backbone checkpoint",
        extra_dirs=[base_checkpoint_path.parent],
    )
    backbone_checkpoint_out = str(resolved_backbone.resolve())

    manifest = dict(manifest)
    manifest["backbone_resolved_from"] = str(resolved_backbone)

    ckpt_state = {
        "mask_head_state_dict": model.mask_head.state_dict(),
        "backbone_checkpoint": backbone_checkpoint_out,
        "backbone_config": backbone_config,
        "config": config,
        "online_learning_manifest": manifest,
    }
    torch.save(ckpt_state, destination_path)

    manifest_path = destination_path.with_suffix(".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def slugify_filename_component(name: str, max_len: int = 80) -> str:
    safe = []
    for ch in str(name):
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        elif ch in (" ", "/", "\\", ":"):
            safe.append("_")
    s = "".join(safe).strip("._")
    if not s:
        s = "image"
    return s[:max_len]
