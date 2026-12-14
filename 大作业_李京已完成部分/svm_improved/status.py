"""只读检查完整测试进度，不将分景/断点指标当作最终实验指标。

运行：python -B status.py --out outputs
只使用标准库；进度来自已刷盘的累计混淆矩阵，最多落后当前九个块。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


FEATURES = ("SVM-1", "SVM-2", "SVM-3", "SVM-4")


def _read(path, optional=False):
    if optional and not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError("File is missing, being written, or unreadable; retry: " + str(path)) from error


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _counts(state, expected_classes, complete):
    result = {}
    for feature in FEATURES:
        cm = state["confusion"][feature]
        if not isinstance(cm, list) or len(cm) != 6 or any(not isinstance(row, list) or len(row) != 6 for row in cm):
            raise ValueError("Invalid six-class confusion shape; retry after checking saved state")
        if any(type(value) is not int or value < 0 for row in cm for value in row):
            raise ValueError("Confusion counts must be nonnegative integers")
        truth_counts = [sum(row) for row in cm]
        if any(value > expected for value, expected in zip(truth_counts, expected_classes)):
            raise ValueError("Saved confusion exceeds the audited truth class counts")
        if complete and truth_counts != expected_classes:
            raise ValueError("Completed tile does not cover all audited valid pixels")
        result[feature] = sum(truth_counts)
    if len(set(result.values())) != 1:
        raise ValueError("Four feature sets have inconsistent saved pixel coverage; retry")
    return result


def _finish_pending(out, run_key, split_sha, expected, n_tiles, n_source_tiles):
    """仅核查轻量JSON及其清单哈希；不再次读取大型预测栅格。"""
    pending = []
    summary_path = out / "test/summary.json"
    summary = _read(summary_path, optional=True)
    if summary is None:
        pending.append("full_test_summary")
    elif (summary.get("run_key") != run_key or
          {row.get("feature_set") for row in summary.get("rows", [])} != set(FEATURES) or
          any(row.get("total_valid_pixels") != expected for row in summary.get("rows", []))):
        pending.append("full_test_summary_mismatch")
    recheck_path = out / "test/raster_recheck.json"
    recheck = _read(recheck_path, optional=True)
    if recheck is None:
        pending.append("raster_recheck")
    else:
        rows = recheck.get("rows", [])
        if ({row.get("feature_set") for row in rows} != set(FEATURES) or len(rows) != 4 or
                any(row.get("valid_pixels") != expected or row.get("confusion_identical") is not True or
                    row.get("all_metrics_identical") is not True or
                    row.get("full_prediction_files_rechecked") != n_tiles for row in rows)):
            pending.append("raster_recheck_mismatch")
    delivery = _read(out / "delivery_manifest.json", optional=True)
    if delivery is None:
        pending.append("delivery_manifest")
    else:
        provenance = delivery.get("provenance", {})
        if (provenance.get("status") != "complete" or provenance.get("test_run_key") != run_key or
                provenance.get("split_sha256") != split_sha or
                provenance.get("test_valid_pixels_per_feature") != expected or
                provenance.get("source_tile_count") != n_source_tiles or
                provenance.get("all_exported_label_count") != n_source_tiles or
                set(provenance.get("feature_sets", [])) != set(FEATURES)):
            pending.append("delivery_provenance_mismatch")
        entries = {item.get("path"): item.get("sha256") for item in delivery.get("files", [])}
        # 打包清单路径相对项目根；--out 可以使用绝对路径。
        for path in (out / "data/manifest.json", out / "data/split.json",
                     out / "test/test_protocol.json", summary_path, recheck_path):
            relative = path.relative_to(out.parent).as_posix()
            if not path.exists() or entries.get(relative) != _sha(path):
                pending.append("delivery_hash_mismatch:" + relative)
    return pending


def status(out):
    out = Path(out).resolve()
    manifest_path = out / "data/manifest.json"
    split_path = out / "data/split.json"
    protocol_path = out / "test/test_protocol.json"
    manifest = _read(manifest_path)
    split = _read(split_path)
    protocol = _read(protocol_path)
    run_key = protocol["run_key"]
    split_sha = _sha(split_path)
    records = {record["id"]: record for record in manifest["records"]}
    test_ids = split["test"]
    if len(set(test_ids)) != len(test_ids) or set(test_ids) - set(records):
        raise ValueError("Test IDs are duplicated or absent from the manifest")
    total_expected = sum(sum(records[key]["class_counts"]) for key in test_ids)
    if total_expected <= 0:
        raise ValueError("No audited valid test pixels")
    processed = dict.fromkeys(FEATURES, 0)
    completed = 0
    incomplete = {}
    stale = []
    for tile_id in test_ids:
        folder = out / "test/tiles" / tile_id
        expected_classes = records[tile_id]["class_counts"]
        complete_path = folder / "complete.json"
        complete = _read(complete_path, optional=True)
        if complete is not None and complete.get("run_key") == run_key:
            if not all((folder / (feature + ".tif")).is_file() for feature in FEATURES):
                raise ValueError("Completed tile is missing a prediction TIFF: " + tile_id)
            counts = _counts(complete, expected_classes, complete=True)
            completed += 1
        else:
            if complete is not None:
                stale.append(str(complete_path))
            checkpoint_path = folder / "checkpoint.json"
            checkpoint = _read(checkpoint_path, optional=True)
            if checkpoint is not None and checkpoint.get("run_key") == run_key:
                next_block = checkpoint["next_block"]
                if type(next_block) is not int or next_block < 0:
                    raise ValueError("Invalid checkpoint next_block: " + tile_id)
                if not all((folder / (feature + ".tif")).is_file() for feature in FEATURES):
                    raise ValueError("Checkpoint is missing a prediction TIFF: " + tile_id)
                counts = _counts(checkpoint, expected_classes, complete=False)
                state = "checkpoint"
            else:
                if checkpoint is not None:
                    stale.append(str(checkpoint_path))
                counts = dict.fromkeys(FEATURES, 0)
                next_block = 0
                state = "not_started_for_current_run"
            incomplete[tile_id] = {"next_block": next_block, "state": state,
                                   "checkpointed_valid_pixels_per_model": counts[FEATURES[0]],
                                   "expected_valid_pixels": sum(expected_classes)}
        for feature in FEATURES:
            processed[feature] += counts[feature]
    if len(set(processed.values())) != 1 or any(value > total_expected for value in processed.values()):
        raise ValueError("Aggregate checkpoint coverage is inconsistent")
    stage = "fulltest"
    pending = []
    if completed == len(test_ids) and all(value == total_expected for value in processed.values()):
        pending = _finish_pending(out, run_key, split_sha, total_expected, len(test_ids), len(records))
        stage = "finishpending" if pending else "complete"
    # 协议/划分可能在状态读取期间被另一运行覆盖；不输出跨运行拼接的进度。
    if _read(protocol_path)["run_key"] != run_key or _sha(split_path) != split_sha:
        raise ValueError("Run protocol changed while reading status; retry")
    return {"stage": stage, "run_key": run_key, "n_test_images": len(test_ids),
            "n_complete_images": completed, "processed_valid_pixels_per_model": processed,
            "total_expected": total_expected,
            "percent": round(100 * processed[FEATURES[0]] / total_expected, 4),
            "current_incomplete_tiles": incomplete, "finish_pending": pending,
            "ignored_stale_state_files": stale,
            "progress_scope": "checkpointed valid pixels only; up to nine in-flight blocks are not counted",
            "completion_scope": "saved raster recheck and delivery provenance/hash records; no large-raster reread",
            "partial_metrics_are_final": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args(argv)
    try:
        result = status(args.out)
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(json.dumps({"stage": "retry", "retry_required": True, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
