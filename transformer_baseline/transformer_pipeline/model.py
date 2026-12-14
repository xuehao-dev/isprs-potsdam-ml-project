"""标准 SegFormer-B1 语义分割模型（4 通道 RGBIR 适配版）。

结构严格保持标准 SegFormer (MiT-B1 编码器 + All-MLP 解码器)，仅将输入层
第一级 Patch Embedding 卷积核通道由 3 扩展至 4（R, G, B, NIR），
RGB 通道继承 ImageNet-1K 预训练权重，NIR 通道初始化为 RGB 权重的均值。
"""

import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerRGBIR(nn.Module):
    """标准 SegFormer-B1 四通道遥感语义分割基线封装。"""

    def __init__(
        self,
        pretrained_backbone: str = "nvidia/mit-b1",
        in_channels: int = 4,
        num_classes: int = 6,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.pretrained_backbone = pretrained_backbone
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        if load_pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                pretrained_backbone,
                num_labels=self.num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            # 供单元测试或离线结构初始化使用（标准 MiT-B1 超参）
            cfg = SegformerConfig(
                num_channels=3,
                num_labels=self.num_classes,
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=256,
            )
            self.net = SegformerForSemanticSegmentation(cfg)

        if self.in_channels != 3:
            self._adapt_input_channels(self.in_channels)

    def _adapt_input_channels(self, in_channels: int) -> None:
        """将第一级 Patch Embedding 卷积由 3 通道无损适配为 4 通道 RGBIR。"""
        old_conv: nn.Conv2d = self.net.segformer.encoder.patch_embeddings[0].proj
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if in_channels > 3:
                mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
                for ch in range(3, in_channels):
                    new_conv.weight[:, ch : ch + 1, :, :] = mean_rgb
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)

        self.net.segformer.encoder.patch_embeddings[0].proj = new_conv
        self.net.config.num_channels = in_channels

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """输入 (B, 4, H, W)，输出与输入同尺寸的六类 logits (B, 6, H, W)。"""
        out = self.net(pixel_values=pixel_values)
        logits = out.logits  # (B, num_classes, H/4, W/4)
        if logits.shape[-2:] != pixel_values.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=pixel_values.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def param_groups(self, encoder_lr: float, decoder_lr: float, weight_decay: float):
        """区分编码器与解码器学习率（SegFormer 原论文常规设置），LayerNorm/bias 不施加权重衰减。"""
        no_decay_keys = ("bias", "layer_norm", "batch_norm", "norm")
        groups = {
            "enc_decay": [],
            "enc_nodecay": [],
            "dec_decay": [],
            "dec_nodecay": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_decoder = "decode_head" in name
            no_decay = p.ndim <= 1 or any(k in name.lower() for k in no_decay_keys)
            key = ("dec_" if is_decoder else "enc_") + ("nodecay" if no_decay else "decay")
            groups[key].append(p)

        return [
            {"params": groups["enc_decay"], "lr": encoder_lr, "weight_decay": weight_decay},
            {"params": groups["enc_nodecay"], "lr": encoder_lr, "weight_decay": 0.0},
            {"params": groups["dec_decay"], "lr": decoder_lr, "weight_decay": weight_decay},
            {"params": groups["dec_nodecay"], "lr": decoder_lr, "weight_decay": 0.0},
        ]


def profile_model(model: nn.Module, device: torch.device, crop_size: int = 512, in_channels: int = 4) -> Dict:
    """统计模型总参数量、可训练参数量与单块 512×512 推理耗时（供报告性能/代价分析使用）。"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.eval()
    dummy = torch.randn(1, in_channels, crop_size, crop_size, device=device)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for _ in range(3):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 20
        for _ in range(n_runs):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_patch = (time.perf_counter() - t0) * 1000.0 / n_runs

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "params_millions": round(total_params / 1e6, 3),
        "patch_size": crop_size,
        "inference_ms_per_512_patch": round(ms_per_patch, 2),
        "fps_512_patches": round(1000.0 / max(ms_per_patch, 1e-6), 2),
    }
