"""全幅 6 景测试集滑窗推理、独立磁盘复核与 SVM 基线横向对比模块。"""

import csv
import json
import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
import tifffile
import torch

from .dataset import compute_grid_positions, make_blend_window, normalize_rgbir
from .metrics import (
    CLASS_NAMES,
    N_CLASSES,
    confusion_from_arrays,
    metrics_from_confusion,
    save_metrics,
)
from .model import SegFormerRGBIR
from .protocol import write_json


def load_trained_model(ckpt_path: Path, device: torch.device):
    """加载训练阶段保存的最优 SegFormer-B1 权重与配置。"""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = SegFormerRGBIR(
        pretrained_backbone=ckpt["pretrained_backbone"],
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        load_pretrained=False,
    )
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_full_tile(
    model: torch.nn.Module,
    img_uint8: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    crop_size: int,
    stride: int,
    eval_bs: int,
    device: torch.device,
    use_amp: bool = True,
    tta: bool = False,
) -> np.ndarray:
    """对单幅 6000×6000×4 影像执行重叠滑窗 + 2D Hann 窗加权概率融合预测。"""
    h, w = img_uint8.shape[:2]
    ys = compute_grid_positions(h, crop_size, stride)
    xs = compute_grid_positions(w, crop_size, stride)
    coords = [(y, x) for y in ys for x in xs]

    blend = make_blend_window(crop_size)
    prob_acc = np.zeros((N_CLASSES, h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)

    for i in range(0, len(coords), eval_bs):
        batch_coords = coords[i : i + eval_bs]
        batch_imgs = [
            normalize_rgbir(img_uint8[y : y + crop_size, x : x + crop_size, :], mean, std)
            for y, x in batch_coords
        ]
        x_t = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            probs = torch.softmax(model(x_t).float(), dim=1)
            if tta:
                probs_hf = torch.softmax(model(torch.flip(x_t, dims=[3])).float(), dim=1)
                probs_vf = torch.softmax(model(torch.flip(x_t, dims=[2])).float(), dim=1)
                probs = (probs + torch.flip(probs_hf, dims=[3]) + torch.flip(probs_vf, dims=[2])) / 3.0

        probs_np = probs.cpu().numpy()
        for (y, x), p in zip(batch_coords, probs_np):
            prob_acc[:, y : y + crop_size, x : x + crop_size] += p * blend[None, :, :]
            weight_acc[y : y + crop_size, x : x + crop_size] += blend

    pred = np.argmax(prob_acc / np.maximum(weight_acc[None, :, :], 1e-6), axis=0).astype(np.uint8)
    return pred


def evaluate_test_set(ctx: Dict, out_dir: Path, cfg: Dict) -> Dict:
    """在 6 景独立测试集（216,000,000 有效像素）上进行全幅推理、复核并与 SVM 对比。"""
    out_dir = Path(out_dir)
    ckpt_path = out_dir / "training" / "best_segformer_b1.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到训练权重: {ckpt_path}，请先执行 train 阶段")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    model, ckpt = load_trained_model(ckpt_path, device)
    if ckpt.get("split_sha256") != ctx["split_sha256"]:
        raise ValueError("权重记录的 split_sha256 与当前共享划分不一致！")

    mean = np.asarray(ckpt["band_stats"]["mean"], dtype=np.float32)
    std = np.asarray(ckpt["band_stats"]["std"], dtype=np.float32)
    cs = int(cfg["crop_size"])
    stride = int(cfg.get("test_stride", 256))
    eval_bs = int(cfg.get("eval_batch_size", 16))
    tta = bool(cfg.get("test_tta", False))
    model_name = cfg["model_name"]

    test_dir = out_dir / "test"
    tiles_dir = test_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    total_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    tile_rows = []
    t_all = time.perf_counter()

    for tile_id in ctx["split"]["test"]:
        t0 = time.perf_counter()
        img_path, lbl_path = ctx["tile_paths"][tile_id]
        img = tifffile.imread(str(img_path))
        lbl = tifffile.imread(str(lbl_path))

        pred = predict_full_tile(
            model=model,
            img_uint8=img,
            mean=mean,
            std=std,
            crop_size=cs,
            stride=stride,
            eval_bs=eval_bs,
            device=device,
            use_amp=use_amp,
            tta=tta,
        )
        tile_sec = time.perf_counter() - t0

        tile_out = tiles_dir / tile_id
        tile_out.mkdir(parents=True, exist_ok=True)
        pred_tif = tile_out / f"{model_name}.tif"
        tifffile.imwrite(str(pred_tif), pred, compression="deflate")

        cm = confusion_from_arrays(lbl, pred)
        t_met = save_metrics(cm, tile_out, model_name)
        total_cm += cm

        tile_rows.append(
            {
                "tile_id": tile_id,
                "model": model_name,
                "oa": round(t_met["oa"], 6),
                "kappa": round(t_met["kappa"], 6),
                "macro_f1": round(t_met["macro_f1"], 6),
                "miou": round(t_met["miou"], 6),
                "valid_pixels": t_met["total_valid_pixels"],
                "inference_seconds": round(tile_sec, 2),
            }
        )
        logging.info(
            "TEST TILE %s | OA=%.4f | Kappa=%.4f | Macro-F1=%.4f | mIoU=%.4f | %.1fs",
            tile_id,
            t_met["oa"],
            t_met["kappa"],
            t_met["macro_f1"],
            t_met["miou"],
            tile_sec,
        )

    total_sec = time.perf_counter() - t_all
    global_metrics = save_metrics(total_cm, test_dir, model_name)

    with (test_dir / "tile_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tile_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tile_rows)

    # 独立磁盘复核：重新读取全部 6 幅已保存的预测 TIFF，验证混淆矩阵 100% 一致且覆盖 216,000,000 像素
    recheck_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for tile_id in ctx["split"]["test"]:
        _, lbl_path = ctx["tile_paths"][tile_id]
        lbl = tifffile.imread(str(lbl_path))
        pred_disk = tifffile.imread(str(tiles_dir / tile_id / f"{model_name}.tif"))
        recheck_cm += confusion_from_arrays(lbl, pred_disk)
    recheck_ok = bool(np.array_equal(total_cm, recheck_cm)) and int(recheck_cm.sum()) == 216000000
    if not recheck_ok:
        raise RuntimeError("独立磁盘复核未通过：混淆矩阵或有效像素数与 216,000,000 不符！")

    recheck_info = {
        "model": model_name,
        "full_prediction_files_rechecked": len(ctx["split"]["test"]),
        "valid_pixels": int(recheck_cm.sum()),
        "confusion_identical": bool(np.array_equal(total_cm, recheck_cm)),
        "passed": recheck_ok,
    }
    write_json(test_dir / "raster_recheck.json", recheck_info)

    summary = {
        "model_name": model_name,
        "best_epoch": int(ckpt["epoch"]),
        "split_sha256": ctx["split_sha256"],
        "test_images": ctx["split"]["test"],
        "crop_size": cs,
        "test_stride": stride,
        "test_tta": tta,
        "total_test_seconds": round(total_sec, 2),
        "seconds_per_tile_avg": round(total_sec / len(ctx["split"]["test"]), 2),
        "metrics": global_metrics,
        "raster_recheck": recheck_info,
    }
    write_json(test_dir / "summary.json", summary)

    # 生成与李京 SVM 基线的同口径横向对比表
    build_svm_comparison(ctx, out_dir, global_metrics, model_name)
    logging.info(
        "TEST GLOBAL %s | OA=%.4f | Kappa=%.4f | Macro-F1=%.4f | mIoU=%.4f | pixels=%d | %.1fs",
        model_name,
        global_metrics["oa"],
        global_metrics["kappa"],
        global_metrics["macro_f1"],
        global_metrics["miou"],
        global_metrics["total_valid_pixels"],
        total_sec,
    )
    return summary


def build_svm_comparison(ctx: Dict, out_dir: Path, tf_metrics: Dict, model_name: str) -> Dict:
    """读取李京 SVM 基线与改进版测试指标，与 Transformer 基线生成同口径横向对比表。"""
    repo_root = Path(ctx["repo_root"])
    test_dir = Path(out_dir) / "test"

    candidates = [
        (
            "SVM-4 (基线, n=1800, 26D)",
            repo_root / "大作业_李京已完成部分/svm_baseline/outputs/test/SVM-4_metrics.json",
        ),
        (
            "SVM-4 (多尺度改进, n=12000, 44D)",
            repo_root / "大作业_李京已完成部分/svm_paper_target/run_12000/test/SVM-4_metrics.json",
        ),
    ]

    rows = []
    loaded_models = {}
    for label, path in candidates:
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            loaded_models[label] = m
            rows.append(_metric_row(label, m))

    loaded_models[model_name] = tf_metrics
    rows.append(_metric_row(model_name, tf_metrics))

    with (test_dir / "comparison_with_svm.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 计算相对 SVM-4 基线的提升幅度
    gains = {}
    base_key = "SVM-4 (基线, n=1800, 26D)"
    if base_key in loaded_models:
        bm = loaded_models[base_key]
        gains["vs_svm4_baseline"] = {
            "oa_pp": round((tf_metrics["oa"] - bm["oa"]) * 100.0, 2),
            "kappa_delta": round(tf_metrics["kappa"] - bm["kappa"], 4),
            "macro_f1_pp": round((tf_metrics["macro_f1"] - bm["macro_f1"]) * 100.0, 2),
            "miou_pp": round((tf_metrics["miou"] - bm["miou"]) * 100.0, 2),
        }
    ms_key = "SVM-4 (多尺度改进, n=12000, 44D)"
    if ms_key in loaded_models:
        mm = loaded_models[ms_key]
        gains["vs_svm4_multiscale"] = {
            "oa_pp": round((tf_metrics["oa"] - mm["oa"]) * 100.0, 2),
            "kappa_delta": round(tf_metrics["kappa"] - mm["kappa"], 4),
            "macro_f1_pp": round((tf_metrics["macro_f1"] - mm["macro_f1"]) * 100.0, 2),
            "miou_pp": round((tf_metrics["miou"] - mm["miou"]) * 100.0, 2),
        }

    comp = {
        "split_sha256": ctx["split_sha256"],
        "valid_pixels": tf_metrics["total_valid_pixels"],
        "rows": rows,
        "gains": gains,
    }
    write_json(test_dir / "comparison_with_svm.json", comp)
    return comp


def _metric_row(label: str, m: Dict) -> Dict:
    row = {
        "model": label,
        "oa": round(m["oa"], 6),
        "kappa": round(m["kappa"], 6),
        "macro_f1": round(m["macro_f1"], 6),
        "miou": round(m["miou"], 6),
        "valid_pixels": int(m["total_valid_pixels"]),
    }
    for pc in m["per_class"]:
        cid = pc["class_id"]
        cname = CLASS_NAMES[cid]
        row[f"f1_{cname}"] = round(pc["f1"], 6)
        row[f"iou_{cname}"] = round(pc["iou"], 6)
    return row
