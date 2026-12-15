"""Resume the frozen SVM and compare its held-out scores with paper targets."""
import argparse
import json
import logging
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

from svm_pipeline import prediction

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    selection = load(HERE / "selection_before_test.json")
    output = HERE / f"run_{selection['n']}"
    config = load(HERE / f"config_{selection['n']}.json")
    manifest = load(output / "data" / "manifest.json")
    split = load(output / "data" / "split.json")
    partitions = [set(split[name]) for name in ("train", "val", "test")]
    if sum(map(len, partitions)) != len(set.union(*partitions)):
        raise ValueError("The image partitions overlap.")
    for record in manifest["records"]:
        for field in ("image", "label"):
            source = args.data_root / record[field]
            if source.stat().st_size != record["fingerprint"][field]["size"]:
                raise ValueError(f"Dataset file size differs from the manifest: {source}")
    feature_set = selection["feature_set"]
    prediction.FEATURE_SETS = [feature_set]
    prediction.evaluate_test(args.data_root, output, manifest, split, config)
    scores = load(output / "test" / f"{feature_set}_metrics.json")
    reference = {"oa": 0.8931, "kappa": 0.8447, "macro_f1": 0.8661, "miou": 0.7708}
    comparison = {
        "reference": "Potsdam DGEN; Kappa inferred from 80.43% plus 4.04 points in the comparison text, which conflicts with 74.47% in the preceding section.",
        "evaluation": "Local held-out test; the paper uses a different image split.",
        "metrics": {
            metric: {
                "reference": value,
                "threshold": 0.9 * value,
                "held_out_score": scores[metric],
                "relative_shortfall": (value - scores[metric]) / value,
                "meets_target": scores[metric] >= 0.9 * value,
            }
            for metric, value in reference.items()
        },
    }
    prediction.write_json(HERE / "target_comparison.json", comparison)


if __name__ == "__main__":
    main()
