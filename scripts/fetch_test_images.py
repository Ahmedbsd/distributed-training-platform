"""Download a few Food-101 *test* images for the trained classes, to try the deployed model.

The training subset was drawn from Food-101's train split; the Hugging Face "validation" split is
Food-101's official test split, so these images were never seen during training or the HPO search.

  python scripts/fetch_test_images.py --per-class 3     # -> data/samples/food101-test/<class>/*.jpg
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_yaml, resolve_path  # noqa: E402
from src.data.food101 import build_index, download_subset, write_manifest  # noqa: E402

TEST_SPLIT = "validation"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--out", default="data/samples/food101-test")
    args = parser.parse_args(argv)

    params = load_yaml(resolve_path("params.yaml"))
    dataset = params["dataset"]
    metadata_file = resolve_path(params["paths"]["shards"]) / "metadata.json"
    classes = json.loads(metadata_file.read_text(encoding="utf-8"))["classes"]
    out = resolve_path(args.out)
    index = build_index(dataset["hf_repo"], dataset["hf_revision"], TEST_SPLIT)
    records = download_subset(index, classes, args.per_class, out)
    write_manifest(records, out)
    print(f"{len(records)} test images ({args.per_class} per class) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
