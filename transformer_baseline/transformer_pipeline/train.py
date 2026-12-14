"""SegFormer-B1 训练模块：AdamW + Warmup Cosine + AMP + 全验证集早停。"""

import csv
import logging
import math
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tifffile
import torch
import torch.nn as nn

from .dataset import BufferedTileTrainLoader, compute_grid_positions, normalize_rgbir
from .metrics import IGNORE_INDEX, N_CLASSES, confusion_from_arrays, metrics_from_confusion
from .model import SegFormerRGBIR, profile_model
from .protocol import write_json


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_validation_tiles(
    model: nn.Module,
    ctx: Dict,
    band_stats: Dict,
    cfg: Dict,
    device: torch.device,
) -> Tuple[float, Dict, np.ndarray]:
    """在全部 6 景验证影像（216,000,000 有效像素）上进行确定性滑窗验证。

    返回：(平均像素交叉熵损失, 全套 6 类指标字典, 6×6 累计混淆矩阵)
    """
    model.eval()
    mean = np.asarray(band_stats["mean"], dtype=np.float32)
    std = np.asarray(band_stats["std"], dtype=np.float32)
    cs = int(cfg["crop_size"])
    stride = int(cfg.get("val_stride", cs))
    eval_bs = int(cfg.get("eval_batch_size", 16))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
    total_loss = 0.0
    total_loss_pixels = 0
    total_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)

    for tile_id in ctx["split"]["val"]:
        img_path, lbl_path = ctx["tile_paths"][tile_id]
        img = tifffile.imread(str(img_path))
        lbl = tifffile.imread(str(lbl_path))
        h, w = img.shape[:2]

        ys = compute_grid_positions(h, cs, stride)
        xs = compute_grid_positions(w, cs, stride)
        coords = [(y, x) for y in ys for x in xs]

        # 验证步长=512 时直接写入 uint8 预测图，避免每景分配 864MB float32 概率缓冲（提速 ~6x）
        pred_tile = np.empty((h, w), dtype=np.uint8)

        for i in range(0, len(coords), eval_bs):
            batch_coords = coords[i : i + eval_bs]
            batch_imgs = [
                normalize_rgbir(img[y : y + cs, x : x + cs, :], mean, std)
                for y, x in batch_coords
            ]
            batch_lbls = [lbl[y : y + cs, x : x + cs].astype(np.int64) for y, x in batch_coords]
            x_t = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device, non_blocking=True)
            y_t = torch.from_numpy(np.stack(batch_lbls, axis=0)).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_t)
                loss = criterion(logits, y_t)

            valid_n = int((y_t != IGNORE_INDEX).sum().item())
            total_loss += float(loss.item())
            total_loss_pixels += valid_n

            preds = logits.argmax(dim=1).to(torch.uint8).cpu().numpy()
            for (y, x), p in zip(batch_coords, preds):
                pred_tile[y : y + cs, x : x + cs] = p

        total_cm += confusion_from_arrays(lbl, pred_tile)

    val_loss = total_loss / max(total_loss_pixels, 1)
    metrics = metrics_from_confusion(total_cm)
    return val_loss, metrics, total_cm


def train_segformer(ctx: Dict, band_stats: Dict, out_dir: Path, cfg: Dict, resume: bool = False) -> Dict:
    """执行完整 SegFormer-B1 训练流程，按验证集 mIoU 早停保存最优模型。"""
    seed = int(cfg["seed"])
    set_global_seed(seed)

    train_dir = Path(out_dir) / "training"
    train_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    logging.info("Building %s on device=%s (amp=%s)", cfg["model_name"], device, use_amp)
    model = SegFormerRGBIR(
        pretrained_backbone=cfg["pretrained_backbone"],
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        load_pretrained=True,
    ).to(device)
    model_profile = profile_model(model, device, crop_size=int(cfg["crop_size"]), in_channels=int(cfg["in_channels"]))
    logging.info(
        "Model params=%.3fM, single 512x512 inference=%.2f ms (%.1f FPS)",
        model_profile["params_millions"],
        model_profile["inference_ms_per_512_patch"],
        model_profile["fps_512_patches"],
    )

    loader = BufferedTileTrainLoader(
        tile_ids=ctx["split"]["train"],
        tile_paths=ctx["tile_paths"],
        mean=band_stats["mean"],
        std=band_stats["std"],
        crop_size=int(cfg["crop_size"]),
        patches_per_tile=int(cfg["patches_per_train_tile"]),
        tile_buffer_size=int(cfg.get("tile_buffer_size", 6)),
        batch_size=int(cfg["batch_size"]),
        aug_cfg=cfg.get("augment", {}),
        seed=seed,
    )

    optimizer = torch.optim.AdamW(
        model.param_groups(
            encoder_lr=float(cfg["encoder_lr"]),
            decoder_lr=float(cfg["decoder_lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
    )
    epochs = int(cfg["epochs"])
    warmup_epochs = int(cfg.get("warmup_epochs", 2))
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    patience = int(cfg.get("early_stopping_patience", 7))

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_miou = -1.0
    best_epoch = -1
    best_val_metrics = None
    no_improve = 0
    start_epoch = 1
    prior_seconds = 0.0
    best_ckpt_path = train_dir / "best_segformer_b1.pt"
    history_csv = train_dir / "training_history.csv"

    if resume and best_ckpt_path.exists() and history_csv.exists():
        ckpt = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict_fp16"].items()}
        model.load_state_dict(state, strict=True)
        with history_csv.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                row_parsed = {
                    "epoch": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]),
                    "val_oa": float(r["val_oa"]),
                    "val_kappa": float(r["val_kappa"]),
                    "val_macro_f1": float(r["val_macro_f1"]),
                    "val_miou": float(r["val_miou"]),
                    "encoder_lr": float(r["encoder_lr"]),
                    "decoder_lr": float(r["decoder_lr"]),
                    "epoch_seconds": float(r["epoch_seconds"]),
                    "val_seconds": float(r["val_seconds"]),
                }
                history.append(row_parsed)
                prior_seconds += row_parsed["epoch_seconds"]
        best_epoch = int(ckpt["epoch"])
        best_val_metrics = ckpt["val_metrics"]
        best_miou = float(best_val_metrics["miou"])
        last_epoch = history[-1]["epoch"] if history else best_epoch
        start_epoch = last_epoch + 1
        no_improve = max(0, last_epoch - best_epoch)
        for _ in range(last_epoch):
            scheduler.step()
        logging.info(
            "RESUMED from epoch %d (best_epoch=%d, best_val_mIoU=%.4f); continuing from epoch %d",
            last_epoch,
            best_epoch,
            best_miou,
            start_epoch,
        )

    t_train_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        n_batches = 0
        for step, (x_b, y_b) in enumerate(loader.iter_epoch(epoch), start=1):
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_b)
                loss = criterion(logits, y_b) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if step % grad_accum == 0 or step == loader.num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(n_batches, 1)
        enc_lr = float(optimizer.param_groups[0]["lr"])
        dec_lr = float(optimizer.param_groups[2]["lr"])
        scheduler.step()

        # 释放训练阶段缓存显存，避免 6GB GPU 在验证阶段触发 WDDM 共享内存换页
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 全幅 6 景验证集评价（216,000,000 有效像素）
        val_t0 = time.perf_counter()
        val_loss, val_metrics, _ = evaluate_validation_tiles(model, ctx, band_stats, cfg, device)
        val_sec = time.perf_counter() - val_t0
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_oa": round(val_metrics["oa"], 6),
            "val_kappa": round(val_metrics["kappa"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_miou": round(val_metrics["miou"], 6),
            "encoder_lr": enc_lr,
            "decoder_lr": dec_lr,
            "epoch_seconds": round(ep_sec, 2),
            "val_seconds": round(val_sec, 2),
        }
        history.append(row)
        with history_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history)

        improved = val_metrics["miou"] > best_miou
        if improved:
            best_miou = val_metrics["miou"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            no_improve = 0
            # 以 float16 保存推理权重 + 完整元数据（~27MB，既省空间又可直接加载）
            fp16_state = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": cfg["model_name"],
                    "pretrained_backbone": cfg["pretrained_backbone"],
                    "in_channels": int(cfg["in_channels"]),
                    "num_classes": int(cfg["num_classes"]),
                    "split_sha256": ctx["split_sha256"],
                    "band_stats": band_stats,
                    "val_metrics": val_metrics,
                    "config": cfg,
                    "state_dict_fp16": fp16_state,
                },
                best_ckpt_path,
            )
            tag = " *BEST*"
        else:
            no_improve += 1
            tag = f" (no_improve={no_improve}/{patience})"

        logging.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | val_OA=%.4f | val_MacroF1=%.4f | val_mIoU=%.4f | lr=%.2e | %.1fs%s",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_metrics["oa"],
            val_metrics["macro_f1"],
            val_metrics["miou"],
            enc_lr,
            ep_sec,
            tag,
        )

        if no_improve >= patience:
            logging.info("Early stopping triggered at epoch %d (best epoch=%d, val_mIoU=%.4f)", epoch, best_epoch, best_miou)
            break

    total_train_sec = prior_seconds + (time.perf_counter() - t_train_start)
    summary = {
        "model_name": cfg["model_name"],
        "pretrained_backbone": cfg["pretrained_backbone"],
        "split_sha256": ctx["split_sha256"],
        "seed": seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "early_stopped": no_improve >= patience,
        "total_training_seconds": round(total_train_sec, 2),
        "checkpoint_path": str(best_ckpt_path.relative_to(Path(out_dir).parent)),
        "model_profile": model_profile,
        "best_validation_metrics": best_val_metrics,
        "config": cfg,
    }
    write_json(train_dir / "summary.json", summary)
    return summary
