import argparse
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument(
    "--results",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "results" / "industrial",
)
args = parser.parse_args()
root = args.results
files = sorted(root.glob("*.json"))
print("files", len(files))
assert len(files) == 14

for path in files:
    result = json.loads(path.read_text())
    manifest = Path(result["manifest"])
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert digest == result["manifest_sha256"], path
    assert result["random_projection_dim"] is None, path
    expected_dim = 2048 if result["backbone"] == "resnet50" else 384
    assert result["feature_dim"] == expected_dim, path
    assert abs(result["afl_test_accuracy"] - result["central_test_accuracy"]) < 1e-12, path
    assert result["afl_vs_central_relative_error"] < 1e-8, path
    print(
        path.name,
        result["afl_test_accuracy"],
        result["afl_test_balanced_accuracy"],
        result["afl_test_macro_f1"],
        result["afl_vs_central_relative_error"],
    )

for backbone in ("resnet50", "deit_small"):
    results = [
        json.loads(path.read_text())
        for path in files
        if path.name.startswith("insplad_") and path.name.endswith(f"{backbone}.json")
    ]
    assert len(results) == 5
    print(
        "InsPLAD mean across five assets",
        backbone,
        "accuracy",
        sum(item["afl_test_accuracy"] for item in results) / 5,
        "balanced_accuracy",
        sum(item["afl_test_balanced_accuracy"] for item in results) / 5,
        "macro_f1",
        sum(item["afl_test_macro_f1"] for item in results) / 5,
    )
