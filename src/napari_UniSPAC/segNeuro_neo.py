from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from napari_UniSPAC.checkpoints import resolve_checkpoint_reference


def _num_groups(num_channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return max(1, groups)


def _strip_module_prefix(state_dict):
    if not state_dict:
        return state_dict
    prefixes = ("module.", "_orig_mod.")
    stripped = dict(state_dict)
    changed = True
    while changed and stripped:
        changed = False
        for prefix in prefixes:
            if all(key.startswith(prefix) for key in stripped):
                stripped = {key[len(prefix) :]: value for key, value in stripped.items()}
                changed = True
    return stripped


def _load_checkpoint_bundle(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict") or checkpoint
        backbone_config = checkpoint.get("backbone_config") or checkpoint.get("config") or {}
        config = checkpoint.get("config") or {}
    else:
        state_dict = checkpoint
        backbone_config = {}
        config = {}
    return checkpoint, _strip_module_prefix(state_dict), backbone_config, config


def _load_checkpoint(checkpoint_path):
    _checkpoint, state_dict, backbone_config, config = _load_checkpoint_bundle(checkpoint_path)
    return state_dict, backbone_config, config


def _as_torch_device(map_location):
    if isinstance(map_location, torch.device):
        return map_location
    return torch.device(map_location)


def _load_frozen_acrlsd_neo(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        backbone_config = checkpoint.get("config", {})
        state_dict = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict") or checkpoint
    else:
        backbone_config = {}
        state_dict = checkpoint

    state_dict = _strip_module_prefix(state_dict)
    base_width = int(backbone_config.get("base_width", 32))
    bottleneck_channels = int(backbone_config.get("bottleneck_channels", 384))
    fusion_width = int(backbone_config.get("fusion_width", 64))

    model = ACRLSDneo(
        in_channels=1,
        base_width=base_width,
        encoder_widths=(base_width, base_width * 2, base_width * 4, base_width * 8),
        bottleneck_channels=bottleneck_channels,
        fusion_width=fusion_width,
        detach_lsd_for_affinity=True,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, backbone_config


def _segem_mask_in_channels(
    fusion_width: int,
    use_teacher_lsd: bool,
    use_prompt_guidance_prior: bool = False,
) -> int:
    channels = 1 + 1 + 2 + fusion_width * 2
    if use_teacher_lsd:
        channels += 6 + fusion_width
    if use_prompt_guidance_prior:
        channels += 1
    return channels


def _infer_use_teacher_lsd(
    backbone_config,
    mask_head_state,
    config=None,
    *,
    use_prompt_guidance_prior=None,
    default: bool = True,
) -> bool:
    if config is not None and "use_teacher_lsd" in config:
        return bool(config["use_teacher_lsd"])
    if not mask_head_state:
        return default

    fusion_width = int(backbone_config.get("fusion_width", 64))
    guidance_choices = (
        (bool(use_prompt_guidance_prior),)
        if use_prompt_guidance_prior is not None
        else (False, True)
    )
    true_channels = {_segem_mask_in_channels(fusion_width, True, flag) for flag in guidance_choices}
    false_channels = {_segem_mask_in_channels(fusion_width, False, flag) for flag in guidance_choices}
    for key in ("fuse.0.conv1.conv.weight", "module.fuse.0.conv1.conv.weight"):
        weight = mask_head_state.get(key)
        if weight is not None and getattr(weight, "ndim", 0) == 4:
            in_channels = int(weight.shape[1])
            if in_channels in true_channels:
                return True
            if in_channels in false_channels:
                return False
    for weight in mask_head_state.values():
        if getattr(weight, "ndim", 0) == 4:
            in_channels = int(weight.shape[1])
            if in_channels in true_channels:
                return True
            if in_channels in false_channels:
                return False
    return default


def _infer_prompt_guidance_prior(
    backbone_config,
    mask_head_state,
    config=None,
    *,
    default: bool = False,
) -> bool:
    if config is not None and "use_prompt_guidance_prior" in config:
        return bool(config["use_prompt_guidance_prior"])
    if not mask_head_state:
        return default

    fusion_width = int(backbone_config.get("fusion_width", 64))
    candidate_channels = {
        _segem_mask_in_channels(fusion_width, True, False): False,
        _segem_mask_in_channels(fusion_width, False, False): False,
        _segem_mask_in_channels(fusion_width, True, True): True,
        _segem_mask_in_channels(fusion_width, False, True): True,
    }
    for key in ("fuse.0.conv1.conv.weight", "module.fuse.0.conv1.conv.weight"):
        weight = mask_head_state.get(key)
        if weight is not None and getattr(weight, "ndim", 0) == 4:
            return candidate_channels.get(int(weight.shape[1]), default)
    for weight in mask_head_state.values():
        if getattr(weight, "ndim", 0) == 4:
            return candidate_channels.get(int(weight.shape[1]), default)
    return default


def _load_frozen_acrlsd_neo3d(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        backbone_config = checkpoint.get("config", {})
        state_dict = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict") or checkpoint
    else:
        backbone_config = {}
        state_dict = checkpoint

    state_dict = _strip_module_prefix(state_dict)
    base_width = int(backbone_config.get("base_width", 16))
    bottleneck_channels = int(backbone_config.get("bottleneck_channels", 160))
    fusion_width = int(backbone_config.get("fusion_width", 32))

    model = ACRLSDneo3D(
        in_channels=1,
        base_width=base_width,
        encoder_widths=(base_width, base_width * 2, base_width * 4),
        bottleneck_channels=bottleneck_channels,
        fusion_width=fusion_width,
        lsd_channels=10,
        affinity_channels=3,
        detach_lsd_for_affinity=True,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, backbone_config


class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.norm = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = self.gate(scale)
        return x * scale


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0, use_se: bool = False):
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, kernel_size=3, stride=1, dropout=0.0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.se = SqueezeExcite(out_channels) if use_se else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.skip(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.se(x)
        x = self.drop(x)
        x = x + residual
        x = self.act(x)
        return x


class TaskHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = None, dropout: float = 0.0):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = in_channels
        self.block = ResidualBlock(in_channels, hidden_channels, dropout=dropout, use_se=False)
        self.proj = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.block(x)
        return self.proj(x)


class ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.block1 = ResidualBlock(out_channels + skip_channels, out_channels, dropout=dropout, use_se=False)
        self.block2 = ResidualBlock(out_channels, out_channels, dropout=dropout, use_se=False)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj(x)
        x = torch.cat([skip, x], dim=1)
        x = self.block1(x)
        x = self.block2(x)
        return x


class MultiScaleFusion(nn.Module):
    def __init__(self, in_channels_list, out_channels: int, dropout: float = 0.0, use_se: bool = True):
        super().__init__()
        self.projs = nn.ModuleList([ConvGNAct(in_ch, out_channels, kernel_size=1) for in_ch in in_channels_list])
        fused_channels = out_channels * len(in_channels_list)
        self.refine = nn.Sequential(
            ResidualBlock(fused_channels, out_channels, dropout=dropout, use_se=use_se),
            ResidualBlock(out_channels, out_channels, dropout=dropout, use_se=False),
        )

    def forward(self, features):
        if not features:
            raise ValueError("features must be non-empty")
        target_size = features[-1].shape[-2:]
        projected = []
        for feat, proj in zip(features, self.projs):
            feat = proj(feat)
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            projected.append(feat)
        fused = torch.cat(projected, dim=1)
        return self.refine(fused)


class FusionDecoder(nn.Module):
    def __init__(self, bottleneck_channels: int, skip_channels, decoder_dropouts):
        super().__init__()
        in_channels = bottleneck_channels
        self.blocks = nn.ModuleList()
        for skip_ch, dropout in zip(reversed(skip_channels), decoder_dropouts):
            self.blocks.append(UpBlock(in_channels, skip_ch, skip_ch, dropout=dropout))
            in_channels = skip_ch

    def forward(self, x, skips):
        outputs = []
        for block, skip in zip(self.blocks, reversed(skips)):
            x = block(x, skip)
            outputs.append(x)
        return x, outputs


class ACRLSDneo(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 32,
        encoder_widths=(32, 64, 128, 256),
        bottleneck_channels: int = 384,
        fusion_width: int = 64,
        detach_lsd_for_affinity: bool = True,
    ):
        super().__init__()
        self.detach_lsd_for_affinity = detach_lsd_for_affinity

        self.stem = nn.Sequential(
            ResidualBlock(in_channels, base_width, dropout=0.0, use_se=False),
            ResidualBlock(base_width, base_width, dropout=0.0, use_se=False),
        )

        encoder_dropouts = [0.0, 0.03, 0.05]
        self.encoder_stages = nn.ModuleList()
        in_ch = base_width
        for out_ch, dropout in zip(encoder_widths[1:], encoder_dropouts):
            self.encoder_stages.append(
                nn.Sequential(
                    DownsampleBlock(in_ch, out_ch),
                    ResidualBlock(out_ch, out_ch, dropout=dropout, use_se=False),
                    ResidualBlock(out_ch, out_ch, dropout=dropout, use_se=False),
                )
            )
            in_ch = out_ch

        self.bottleneck = nn.Sequential(
            DownsampleBlock(encoder_widths[-1], bottleneck_channels),
            ResidualBlock(bottleneck_channels, bottleneck_channels, dropout=0.10, use_se=True),
            ResidualBlock(bottleneck_channels, bottleneck_channels, dropout=0.10, use_se=True),
        )

        decoder_dropouts = [0.08, 0.05, 0.03, 0.0]
        self.lsd_decoder = FusionDecoder(bottleneck_channels, encoder_widths, decoder_dropouts)
        self.affinity_decoder = FusionDecoder(bottleneck_channels, encoder_widths, decoder_dropouts)

        decoder_scale_channels = list(reversed(encoder_widths))
        encoder_scale_channels = list(reversed(encoder_widths))

        self.encoder_fusion = MultiScaleFusion(encoder_scale_channels, fusion_width, dropout=0.03, use_se=False)
        self.lsd_scale_fusion = MultiScaleFusion(decoder_scale_channels, fusion_width, dropout=0.05, use_se=True)
        self.affinity_scale_fusion = MultiScaleFusion(decoder_scale_channels, fusion_width, dropout=0.05, use_se=True)

        self.lsd_refine = nn.Sequential(
            ResidualBlock(fusion_width * 2, fusion_width, dropout=0.03, use_se=True),
            SqueezeExcite(fusion_width),
        )
        self.lsd_head = TaskHead(fusion_width, 6, hidden_channels=fusion_width, dropout=0.02)

        affinity_in_channels = fusion_width * 3 + base_width + in_channels + 6
        self.affinity_refine = nn.Sequential(
            ResidualBlock(affinity_in_channels, fusion_width, dropout=0.05, use_se=True),
            ResidualBlock(fusion_width, fusion_width, dropout=0.03, use_se=False),
            SqueezeExcite(fusion_width),
        )
        self.affinity_head = TaskHead(fusion_width, 2, hidden_channels=fusion_width, dropout=0.02)

    def _encode(self, x):
        skips = []
        x = self.stem(x)
        skips.append(x)
        for stage in self.encoder_stages:
            x = stage(x)
            skips.append(x)
        x = self.bottleneck(x)
        return x, skips

    def forward_with_intermediates(self, x):
        bottleneck, skips = self._encode(x)

        lsd_last, lsd_scales = self.lsd_decoder(bottleneck, skips)
        affinity_last, affinity_scales = self.affinity_decoder(bottleneck, skips)

        encoder_fused = self.encoder_fusion(list(reversed(skips)))
        lsd_fused = self.lsd_scale_fusion(lsd_scales)
        lsd_feat = self.lsd_refine(torch.cat([lsd_fused, encoder_fused], dim=1))
        lsd_logits = self.lsd_head(lsd_feat)
        lsd_prob = torch.sigmoid(lsd_logits)

        affinity_fused = self.affinity_scale_fusion(affinity_scales)
        lsd_for_affinity = lsd_feat.detach() if self.detach_lsd_for_affinity else lsd_feat
        prob_for_affinity = lsd_prob.detach() if self.detach_lsd_for_affinity else lsd_prob

        if affinity_last.shape[-2:] != lsd_feat.shape[-2:]:
            affinity_last = F.interpolate(
                affinity_last,
                size=lsd_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        affinity_input = torch.cat(
            [affinity_fused, affinity_last, encoder_fused, x, lsd_for_affinity, prob_for_affinity],
            dim=1,
        )
        affinity_feat = self.affinity_refine(affinity_input)
        affinity_logits = self.affinity_head(affinity_feat)

        return {
            "encoder_fused": encoder_fused,
            "lsd_last": lsd_last,
            "lsd_scales": lsd_scales,
            "lsd_feat": lsd_feat,
            "lsd_logits": lsd_logits,
            "lsd_prob": lsd_prob,
            "affinity_last": affinity_last,
            "affinity_scales": affinity_scales,
            "affinity_feat": affinity_feat,
            "affinity_logits": affinity_logits,
        }

    def forward(self, x):
        outputs = self.forward_with_intermediates(x)
        return outputs["lsd_logits"], outputs["affinity_logits"]


class SegMaskHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            ResidualBlock(in_channels, hidden_channels, dropout=0.05, use_se=True),
            ResidualBlock(hidden_channels, hidden_channels, dropout=0.05, use_se=False),
            SqueezeExcite(hidden_channels),
            ResidualBlock(hidden_channels, hidden_channels, dropout=0.03, use_se=False),
        )
        self.head = TaskHead(hidden_channels, 1, hidden_channels=hidden_channels, dropout=0.02)

    def forward(self, x):
        x = self.fuse(x)
        return self.head(x)


class ConvNormAct3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.norm = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x


class SqueezeExcite3d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv3d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = self.gate(scale)
        return x * scale


class ResidualBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0, use_se: bool = False):
        super().__init__()
        self.conv1 = ConvNormAct3d(in_channels, out_channels, kernel_size=3, stride=1, dropout=0.0)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.se = SqueezeExcite3d(out_channels) if use_se else nn.Identity()
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.skip(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.se(x)
        x = self.drop(x)
        x = x + residual
        x = self.act(x)
        return x


class TaskHead3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = None, dropout: float = 0.0):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = in_channels
        self.block = ResidualBlock3d(in_channels, hidden_channels, dropout=dropout, use_se=False)
        self.proj = nn.Conv3d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.block(x)
        return self.proj(x)


class ConvGNAct3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownsampleBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride=2):
        super().__init__()
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock3d(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.block1 = ResidualBlock3d(out_channels + skip_channels, out_channels, dropout=dropout, use_se=False)
        self.block2 = ResidualBlock3d(out_channels, out_channels, dropout=dropout, use_se=False)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = self.proj(x)
        x = torch.cat([skip, x], dim=1)
        x = self.block1(x)
        x = self.block2(x)
        return x


class MultiScaleFusion3d(nn.Module):
    def __init__(self, in_channels_list, out_channels: int, dropout: float = 0.0, use_se: bool = True):
        super().__init__()
        self.projs = nn.ModuleList([ConvGNAct3d(in_ch, out_channels, kernel_size=1) for in_ch in in_channels_list])
        fused_channels = out_channels * len(in_channels_list)
        self.refine = nn.Sequential(
            ResidualBlock3d(fused_channels, out_channels, dropout=dropout, use_se=use_se),
            ResidualBlock3d(out_channels, out_channels, dropout=dropout, use_se=False),
        )

    def forward(self, features):
        if not features:
            raise ValueError("features must be non-empty")
        target_size = features[-1].shape[-3:]
        projected = []
        for feat, proj in zip(features, self.projs):
            feat = proj(feat)
            if feat.shape[-3:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="trilinear", align_corners=False)
            projected.append(feat)
        fused = torch.cat(projected, dim=1)
        return self.refine(fused)


class FusionDecoder3d(nn.Module):
    def __init__(self, bottleneck_channels: int, skip_channels, decoder_dropouts):
        super().__init__()
        in_channels = bottleneck_channels
        self.blocks = nn.ModuleList()
        for skip_ch, dropout in zip(reversed(skip_channels), decoder_dropouts):
            self.blocks.append(UpBlock3d(in_channels, skip_ch, skip_ch, dropout=dropout))
            in_channels = skip_ch

    def forward(self, x, skips):
        outputs = []
        for block, skip in zip(self.blocks, reversed(skips)):
            x = block(x, skip)
            outputs.append(x)
        return x, outputs


class ACRLSDneo3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 16,
        encoder_widths=(16, 32, 64),
        bottleneck_channels: int = 160,
        fusion_width: int = 32,
        lsd_channels: int = 10,
        affinity_channels: int = 3,
        detach_lsd_for_affinity: bool = True,
    ):
        super().__init__()
        self.detach_lsd_for_affinity = detach_lsd_for_affinity
        downsample_factors = ((2, 2, 1), (2, 2, 1), (2, 2, 2))

        self.stem = nn.Sequential(
            ResidualBlock3d(in_channels, base_width, dropout=0.0, use_se=False),
            ResidualBlock3d(base_width, base_width, dropout=0.0, use_se=False),
        )

        encoder_dropouts = [0.0, 0.03]
        self.encoder_stages = nn.ModuleList()
        in_ch = base_width
        for out_ch, dropout, stride in zip(encoder_widths[1:], encoder_dropouts, downsample_factors[:-1]):
            self.encoder_stages.append(
                nn.Sequential(
                    DownsampleBlock3d(in_ch, out_ch, stride=stride),
                    ResidualBlock3d(out_ch, out_ch, dropout=dropout, use_se=False),
                    ResidualBlock3d(out_ch, out_ch, dropout=dropout, use_se=False),
                )
            )
            in_ch = out_ch

        self.bottleneck = nn.Sequential(
            DownsampleBlock3d(encoder_widths[-1], bottleneck_channels, stride=downsample_factors[-1]),
            ResidualBlock3d(bottleneck_channels, bottleneck_channels, dropout=0.08, use_se=True),
            ResidualBlock3d(bottleneck_channels, bottleneck_channels, dropout=0.08, use_se=True),
        )

        decoder_dropouts = [0.05, 0.03, 0.0]
        self.lsd_decoder = FusionDecoder3d(bottleneck_channels, encoder_widths, decoder_dropouts)
        self.affinity_decoder = FusionDecoder3d(bottleneck_channels, encoder_widths, decoder_dropouts)

        decoder_scale_channels = list(reversed(encoder_widths))
        encoder_scale_channels = list(reversed(encoder_widths))

        self.encoder_fusion = MultiScaleFusion3d(encoder_scale_channels, fusion_width, dropout=0.03, use_se=False)
        self.lsd_scale_fusion = MultiScaleFusion3d(decoder_scale_channels, fusion_width, dropout=0.05, use_se=True)
        self.affinity_scale_fusion = MultiScaleFusion3d(decoder_scale_channels, fusion_width, dropout=0.05, use_se=True)

        self.lsd_refine = nn.Sequential(
            ResidualBlock3d(fusion_width * 2, fusion_width, dropout=0.03, use_se=True),
            SqueezeExcite3d(fusion_width),
        )
        self.lsd_head = TaskHead3d(fusion_width, lsd_channels, hidden_channels=fusion_width, dropout=0.02)

        affinity_in_channels = fusion_width * 3 + base_width + in_channels + lsd_channels
        self.affinity_refine = nn.Sequential(
            ResidualBlock3d(affinity_in_channels, fusion_width, dropout=0.05, use_se=True),
            ResidualBlock3d(fusion_width, fusion_width, dropout=0.03, use_se=False),
            SqueezeExcite3d(fusion_width),
        )
        self.affinity_head = TaskHead3d(fusion_width, affinity_channels, hidden_channels=fusion_width, dropout=0.02)

    def _encode(self, x):
        skips = []
        x = self.stem(x)
        skips.append(x)
        for stage in self.encoder_stages:
            x = stage(x)
            skips.append(x)
        x = self.bottleneck(x)
        return x, skips


class SegMaskHead3d(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            ResidualBlock3d(in_channels, hidden_channels, dropout=0.05, use_se=True),
            ResidualBlock3d(hidden_channels, hidden_channels, dropout=0.05, use_se=False),
            SqueezeExcite3d(hidden_channels),
            ResidualBlock3d(hidden_channels, hidden_channels, dropout=0.03, use_se=False),
        )
        self.head = TaskHead3d(hidden_channels, 1, hidden_channels=hidden_channels, dropout=0.02)

    def forward(self, x):
        x = self.fuse(x)
        return self.head(x)


class segEM2d(nn.Module):
    def __init__(
        self,
        backbone_config=None,
        mask_width: int = 96,
        use_teacher_lsd: bool = True,
        use_prompt_guidance_prior: bool = True,
        prompt_guidance_iters: int = 64,
    ):
        super().__init__()
        backbone_config = backbone_config or {}
        base_width = int(backbone_config.get("base_width", 32))
        bottleneck_channels = int(backbone_config.get("bottleneck_channels", 384))
        fusion_width = int(backbone_config.get("fusion_width", 64))
        self.use_teacher_lsd = bool(use_teacher_lsd)
        self.use_prompt_guidance_prior = bool(use_prompt_guidance_prior)
        self.prompt_guidance_iters = int(max(1, prompt_guidance_iters))
        self.model_affinity = ACRLSDneo(
            in_channels=1,
            base_width=base_width,
            encoder_widths=(base_width, base_width * 2, base_width * 4, base_width * 8),
            bottleneck_channels=bottleneck_channels,
            fusion_width=fusion_width,
            detach_lsd_for_affinity=True,
        )
        self.mask_head = SegMaskHead(
            _segem_mask_in_channels(
                fusion_width,
                self.use_teacher_lsd,
                self.use_prompt_guidance_prior,
            ),
            hidden_channels=mask_width,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.model_affinity.eval()
        return self

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location="cpu", extra_dirs=None):
        checkpoint_path = Path(checkpoint_path)
        checkpoint, state_dict, backbone_config, config = _load_checkpoint_bundle(checkpoint_path)
        device = _as_torch_device(map_location)
        inferred_use_prompt_guidance_prior = _infer_prompt_guidance_prior(
            backbone_config,
            state_dict,
            config,
            default=False,
        )
        inferred_use_teacher_lsd = _infer_use_teacher_lsd(
            backbone_config,
            state_dict,
            config,
            use_prompt_guidance_prior=inferred_use_prompt_guidance_prior,
            default=True,
        )
        model = cls(
            backbone_config=backbone_config,
            mask_width=int(config.get("mask_width", 96)),
            use_teacher_lsd=inferred_use_teacher_lsd,
            use_prompt_guidance_prior=inferred_use_prompt_guidance_prior,
            prompt_guidance_iters=int(config.get("prompt_guidance_iters", 64)),
        )

        if isinstance(checkpoint, dict) and (
            "mask_head_state_dict" in checkpoint or "backbone_checkpoint" in checkpoint or config.get("backbone_checkpoint")
        ):
            backbone_reference = checkpoint.get("backbone_checkpoint") or config.get("backbone_checkpoint")
            backbone_checkpoint_path = resolve_checkpoint_reference(
                backbone_reference,
                label="segEM2d backbone checkpoint",
                extra_dirs=[checkpoint_path.parent, *(extra_dirs or [])],
            )
            model.model_affinity, model.backbone_config = _load_frozen_acrlsd_neo(backbone_checkpoint_path, device)
            mask_head_state = _strip_module_prefix(
                checkpoint.get("ema_state_dict") or checkpoint.get("mask_head_state_dict") or {}
            )
            model.mask_head.load_state_dict(mask_head_state, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)

        model = model.to(device)
        model.eval()
        return model

    def _teacher_forward(self, x_raw):
        with torch.no_grad():
            teacher = self.model_affinity.forward_with_intermediates(x_raw)
            affinity_logits = teacher["affinity_logits"]
            affinity_prob = torch.sigmoid(affinity_logits)

        return {
            "encoder_fused": teacher["encoder_fused"],
            "lsd_feat": teacher["lsd_feat"],
            "affinity_feat": teacher["affinity_feat"],
            "lsd_logits": teacher["lsd_logits"],
            "lsd_prob": teacher["lsd_prob"],
            "affinity_logits": affinity_logits,
            "affinity_prob": affinity_prob,
        }

    def predict_teacher_outputs(self, x_raw, *, use_teacher_lsd=None):
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        return self._teacher_forward(x_raw)

    @staticmethod
    def _propagate_prompt_seed(seed: torch.Tensor, merge_x: torch.Tensor, merge_y: torch.Tensor, n_iters: int) -> torch.Tensor:
        score = seed.clamp(0.0, 1.0)
        for _ in range(int(max(1, n_iters))):
            left_to_right = F.pad(score[:, :, :, :-1] * merge_x[:, :, :, :-1], (1, 0, 0, 0))
            right_to_left = F.pad(score[:, :, :, 1:] * merge_x[:, :, :, :-1], (0, 1, 0, 0))
            top_to_bottom = F.pad(score[:, :, :-1, :] * merge_y[:, :, :-1, :], (0, 0, 1, 0))
            bottom_to_top = F.pad(score[:, :, 1:, :] * merge_y[:, :, :-1, :], (0, 0, 0, 1))
            score = torch.maximum(
                score,
                torch.maximum(
                    torch.maximum(left_to_right, right_to_left),
                    torch.maximum(top_to_bottom, bottom_to_top),
                ),
            )
        return score

    def _prompt_guidance_prior(self, x_prompt: torch.Tensor, teacher: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.use_prompt_guidance_prior:
            return x_prompt.new_zeros((x_prompt.shape[0], 1, x_prompt.shape[2], x_prompt.shape[3]))

        pos_seed = torch.clamp((x_prompt - 0.70) / 0.30, min=0.0, max=1.0)
        neg_seed = torch.clamp((-x_prompt - 0.20) / 0.80, min=0.0, max=1.0)

        merge_x = 1.0 - teacher["affinity_prob"][:, 0:1].detach()
        merge_y = 1.0 - teacher["affinity_prob"][:, 1:2].detach()
        lsd_support = torch.mean(teacher["lsd_prob"].detach(), dim=1, keepdim=True)
        edge_lsd_x = torch.sqrt(
            torch.clamp(lsd_support[:, :, :, :-1] * lsd_support[:, :, :, 1:], min=0.0, max=1.0)
        )
        edge_lsd_y = torch.sqrt(
            torch.clamp(lsd_support[:, :, :-1, :] * lsd_support[:, :, 1:, :], min=0.0, max=1.0)
        )
        merge_x = merge_x.clone()
        merge_y = merge_y.clone()
        merge_x[:, :, :, :-1] = merge_x[:, :, :, :-1] * edge_lsd_x
        merge_y[:, :, :-1, :] = merge_y[:, :, :-1, :] * edge_lsd_y

        aff_interior = torch.clamp(0.5 * (merge_x + merge_y), min=0.0, max=1.0)
        interior = torch.clamp(0.65 * aff_interior + 0.35 * lsd_support, min=0.0, max=1.0)

        pos_reach = self._propagate_prompt_seed(pos_seed, merge_x, merge_y, self.prompt_guidance_iters)
        neg_reach = self._propagate_prompt_seed(neg_seed, merge_x, merge_y, max(8, self.prompt_guidance_iters // 2))
        prior = torch.clamp(pos_reach - 0.85 * neg_reach, min=0.0, max=1.0)
        return prior * interior

    def _build_mask_input(self, x_raw, x_prompt, teacher, *, use_teacher_lsd=None):
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_prompt.ndim == 3:
            x_prompt = x_prompt.unsqueeze(1)

        if use_teacher_lsd is None:
            use_teacher_lsd = self.use_teacher_lsd
        else:
            use_teacher_lsd = bool(use_teacher_lsd)

        mask_parts = [
            x_raw,
            x_prompt,
            teacher["affinity_prob"],
            teacher["encoder_fused"],
            teacher["affinity_feat"],
        ]
        if use_teacher_lsd:
            mask_parts.insert(2, teacher["lsd_prob"])
            mask_parts.insert(5, teacher["lsd_feat"])
        if self.use_prompt_guidance_prior:
            mask_parts.append(self._prompt_guidance_prior(x_prompt, teacher))
        return torch.cat(mask_parts, dim=1)

    def predict_mask_with_teacher(self, x_raw, x_prompt, teacher=None, *, use_teacher_lsd=None):
        if teacher is None:
            teacher = self.predict_teacher_outputs(x_raw, use_teacher_lsd=use_teacher_lsd)
        mask_input = self._build_mask_input(
            x_raw,
            x_prompt,
            teacher,
            use_teacher_lsd=use_teacher_lsd,
        )
        mask_logits = self.mask_head(mask_input)
        mask_prob = torch.sigmoid(mask_logits)
        return mask_prob, teacher

    def forward_prompt(self, x_raw, x_prompt):
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_prompt.ndim == 3:
            x_prompt = x_prompt.unsqueeze(1)
        teacher = self._teacher_forward(x_raw)
        prompt_logits = self.mask_head(self._build_mask_input(x_raw, x_prompt, teacher))
        return prompt_logits, teacher

    def forward(self, x_raw, x_prompt):
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_prompt.ndim == 3:
            x_prompt = x_prompt.unsqueeze(1)
        prompt_logits, teacher = self.forward_prompt(x_raw, x_prompt)
        mask_prob = torch.sigmoid(prompt_logits)
        return mask_prob, teacher["lsd_prob"], teacher["affinity_prob"]


class segEM_3d_trace(nn.Module):
    def __init__(self, backbone_config=None, mask_width: int = 96):
        super().__init__()
        backbone_config = backbone_config or {}
        base_width = int(backbone_config.get("base_width", 16))
        bottleneck_channels = int(backbone_config.get("bottleneck_channels", 160))
        fusion_width = int(backbone_config.get("fusion_width", 32))
        lsd_channels = int(backbone_config.get("lsd_channels", 10))
        affinity_channels = int(backbone_config.get("affinity_channels", 3))

        self.model_affinity = ACRLSDneo3D(
            in_channels=1,
            base_width=base_width,
            encoder_widths=(base_width, base_width * 2, base_width * 4),
            bottleneck_channels=bottleneck_channels,
            fusion_width=fusion_width,
            lsd_channels=lsd_channels,
            affinity_channels=affinity_channels,
            detach_lsd_for_affinity=True,
        )
        self.mask_head = SegMaskHead3d(1 + 1 + lsd_channels + affinity_channels + fusion_width * 3, hidden_channels=mask_width)

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location="cpu", extra_dirs=None):
        checkpoint_path = Path(checkpoint_path)
        checkpoint, state_dict, backbone_config, config = _load_checkpoint_bundle(checkpoint_path)
        device = _as_torch_device(map_location)
        model = cls(backbone_config=backbone_config, mask_width=int(config.get("mask_width", 96)))

        if isinstance(checkpoint, dict) and (
            "mask_head_state_dict" in checkpoint or "backbone_checkpoint" in checkpoint or config.get("backbone_checkpoint")
        ):
            backbone_reference = checkpoint.get("backbone_checkpoint") or config.get("backbone_checkpoint")
            backbone_checkpoint_path = resolve_checkpoint_reference(
                backbone_reference,
                label="segEM3d_trace backbone checkpoint",
                extra_dirs=[checkpoint_path.parent, *(extra_dirs or [])],
            )
            model.model_affinity, model.backbone_config = _load_frozen_acrlsd_neo3d(backbone_checkpoint_path, device)
            mask_head_state = _strip_module_prefix(
                checkpoint.get("ema_state_dict") or checkpoint.get("mask_head_state_dict") or {}
            )
            model.mask_head.load_state_dict(mask_head_state, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)

        model = model.to(device)
        model.eval()
        return model

    def _teacher_forward(self, x_raw):
        with torch.no_grad():
            bottleneck, skips = self.model_affinity._encode(x_raw)
            _lsd_last, lsd_scales = self.model_affinity.lsd_decoder(bottleneck, skips)
            affinity_last, affinity_scales = self.model_affinity.affinity_decoder(bottleneck, skips)

            encoder_fused = self.model_affinity.encoder_fusion(list(reversed(skips)))
            lsd_fused = self.model_affinity.lsd_scale_fusion(lsd_scales)
            lsd_feat = self.model_affinity.lsd_refine(torch.cat([lsd_fused, encoder_fused], dim=1))
            lsd_logits = self.model_affinity.lsd_head(lsd_feat)
            lsd_prob = torch.sigmoid(lsd_logits)

            affinity_fused = self.model_affinity.affinity_scale_fusion(affinity_scales)
            lsd_for_affinity = lsd_feat.detach() if self.model_affinity.detach_lsd_for_affinity else lsd_feat
            prob_for_affinity = lsd_prob.detach() if self.model_affinity.detach_lsd_for_affinity else lsd_prob

            if affinity_last.shape[-3:] != lsd_feat.shape[-3:]:
                affinity_last = F.interpolate(
                    affinity_last,
                    size=lsd_feat.shape[-3:],
                    mode="trilinear",
                    align_corners=False,
                )

            affinity_input = torch.cat(
                [affinity_fused, affinity_last, encoder_fused, x_raw, lsd_for_affinity, prob_for_affinity],
                dim=1,
            )
            affinity_feat = self.model_affinity.affinity_refine(affinity_input)
            affinity_logits = self.model_affinity.affinity_head(affinity_feat)
            affinity_prob = torch.sigmoid(affinity_logits)

        return {
            "encoder_fused": encoder_fused,
            "lsd_feat": lsd_feat,
            "affinity_feat": affinity_feat,
            "lsd_prob": lsd_prob,
            "affinity_prob": affinity_prob,
        }

    def forward(self, x_raw, gt_mask2d_slice0):
        if x_raw.ndim == 4:
            x_raw = x_raw.unsqueeze(1)
        if gt_mask2d_slice0.ndim == 4:
            gt_mask2d_slice0 = gt_mask2d_slice0.squeeze(1)

        teacher = self._teacher_forward(x_raw)
        seed_volume = torch.zeros_like(x_raw)
        seed_volume[:, 0, :, :, 0] = gt_mask2d_slice0

        mask_input = torch.cat(
            [
                x_raw,
                seed_volume,
                teacher["lsd_prob"],
                teacher["affinity_prob"],
                teacher["encoder_fused"],
                teacher["lsd_feat"],
                teacher["affinity_feat"],
            ],
            dim=1,
        )
        mask_logits = self.mask_head(mask_input)
        mask_prob = torch.sigmoid(mask_logits)
        return mask_prob, teacher["affinity_prob"], teacher["lsd_prob"]


class segEM3d(nn.Module):
    def __init__(self, model_mask_2d=None, model_trace_3d=None):
        super().__init__()
        self.model_mask_2d = model_mask_2d if model_mask_2d is not None else segEM2d()
        self.model_trace_3d = model_trace_3d if model_trace_3d is not None else segEM_3d_trace()

    @classmethod
    def load_from_checkpoint(cls, checkpoint_2d_path, checkpoint_3d_path, map_location="cpu"):
        return cls(
            model_mask_2d=segEM2d.load_from_checkpoint(checkpoint_2d_path, map_location=map_location),
            model_trace_3d=segEM_3d_trace.load_from_checkpoint(checkpoint_3d_path, map_location=map_location),
        )

    def forward(self, x_raw, x_prompt):
        y_mask2d_slice0, _, _ = self.model_mask_2d(x_raw[:, :, :, :, 0], x_prompt)
        seed_slice0 = (y_mask2d_slice0.detach().squeeze(1) > 0.5).float()
        y_mask3d, y_affinity, y_lsds = self.model_trace_3d(x_raw, seed_slice0)
        return y_mask3d, y_mask2d_slice0, y_affinity, y_lsds
