"""ISPRS Potsdam 六分类标准 Transformer 基线（SegFormer-B1）统一入口。

示例：
  python run_transformer.py all --root .. --out outputs --config configs/segformer_b1.json
  python run_transformer.py stats --root .. --out outputs
  python run_transformer.py train --root .. --out outputs --config configs/segformer_b1.json
  python run_transformer.py evaluate --root .. --out outputs --config configs/segformer_b1.json
  python run_transformer.py visualize --root .. --out outputs --config configs/segformer_b1.json
  python run_transformer.py report --root .. --out outputs --config configs/segformer_b1.json
"""

# 注意：在 Windows conda 环境下优先导入 PIL，避免与后续二进制库 DLL 加载顺序冲突
import PIL.Image  # noqa: F401

import argparse
import importlib.metadata
import json
import logging
import platform
import sys
import time
from pathlib import Path

import torch

from transformer_pipeline.evaluate import evaluate_test_set
from transformer_pipeline.protocol import (
    compute_or_load_train_band_stats,
    load_shared_protocol,
    write_json,
)
from transformer_pipeline.report import build_transformer_report
from transformer_pipeline.train import train_segformer
from transformer_pipeline.visualize import generate_all_visualizations


def record_environment(out_dir: Path, cfg: dict) -> dict:
    pkgs = [
        "torch",
        "torchvision",
        "transformers",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "seaborn",
        "pillow",
        "tifffile",
        "scikit-learn",
        "tqdm",
    ]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"

    env = {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "versions": versions,
        "config": cfg,
    }
    write_json(out_dir / "environment.json", env)
    return env


def main():
    parser = argparse.ArgumentParser(description="Potsdam 六分类 SegFormer-B1 Transformer 基线")
    parser.add_argument(
        "stage",
        choices=["stats", "train", "evaluate", "visualize", "report", "all"],
        help="运行阶段（all 将依次执行 stats -> train -> evaluate -> visualize -> report）",
    )
    parser.add_argument("--root", default="..", help="仓库根目录（包含 4_Ortho_RGBIR 与大作业_李京已完成部分）")
    parser.add_argument("--out", default="outputs", help="输出目录")
    parser.add_argument("--config", default="configs/segformer_b1.json", help="配置文件路径")
    parser.add_argument("--shared-data", default=None, help="可选：自定义共享协议目录")
    parser.add_argument("--epochs", type=int, default=None, help="可选：覆盖配置中的训练轮数")
    parser.add_argument("--patches-per-tile", type=int, default=None, help="可选：覆盖每景每轮采样块数")
    parser.add_argument("--resume", action="store_true", help="从已有 best checkpoint 与历史记录续训")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.patches_per_tile is not None:
        cfg["patches_per_train_tile"] = int(args.patches_per_tile)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(out_dir / "experiment.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    t0 = time.perf_counter()
    record_environment(out_dir, cfg)
    ctx = load_shared_protocol(Path(args.root), Path(args.shared_data) if args.shared_data else None)
    logging.info(
        "Shared protocol verified | split_sha256=%s | train=%d val=%d test=%d",
        ctx["split_sha256"][:12],
        len(ctx["split"]["train"]),
        len(ctx["split"]["val"]),
        len(ctx["split"]["test"]),
    )

    stages = (
        ["stats", "train", "evaluate", "visualize", "report"]
        if args.stage == "all"
        else [args.stage]
    )

    band_stats = None
    for st in stages:
        logging.info("========== STAGE: %s ==========", st)
        if st == "stats":
            band_stats = compute_or_load_train_band_stats(ctx, out_dir / "data" / "train_band_stats.json")
            logging.info("Train-only band mean=%s std=%s", band_stats["mean"], band_stats["std"])
        elif st == "train":
            if band_stats is None:
                band_stats = compute_or_load_train_band_stats(ctx, out_dir / "data" / "train_band_stats.json")
            train_segformer(ctx, band_stats, out_dir, cfg, resume=args.resume)
        elif st == "evaluate":
            evaluate_test_set(ctx, out_dir, cfg)
        elif st == "visualize":
            generate_all_visualizations(ctx, out_dir, cfg)
        elif st == "report":
            rp = build_transformer_report(ctx, out_dir, cfg)
            logging.info("Report written to %s", rp)

    logging.info("ALL DONE (%s) in %.1fs", args.stage, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
