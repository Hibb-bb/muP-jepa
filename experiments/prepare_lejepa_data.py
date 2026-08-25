#!/usr/bin/env python
"""Populate the exact cache used by the official LeJEPA benchmark dataset."""

from __future__ import annotations

import argparse

import stable_pretraining as spt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["imagenette", "hf-imagenet"],
        default="imagenette",
    )
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()

    if args.dataset == "imagenette":
        dataset_name = "frgfm/imagenette"
        dataset_kwargs = {
            "data_dir": "320px",
            "revision": "refs/convert/parquet",
        }
    else:
        dataset_name = "ILSVRC/imagenet-1k"
        dataset_kwargs = {}

    for split in ("train", "validation"):
        dataset = spt.data.HFDataset(
            dataset_name,
            split=split,
            cache_dir=args.data_root,
            **dataset_kwargs,
        )
        print(f"{dataset_name} {split}: {len(dataset)} samples", flush=True)


if __name__ == "__main__":
    main()
