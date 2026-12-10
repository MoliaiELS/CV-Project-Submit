"""Preflight and replay the two published Re10k warp_gated view lists for warp_only."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[2]
M0 = "ea66b934c536937d8f7cfed860eb1110a4c36d51b586347f23b7392d5aa8635a"
R1_GATED = "4e0dce2df6f0910fc7ebd3bf79a67787ef624dee48188933d4cb6334f9ebef8c"
SCENE = "6d12b107dee853ecd0dcf41648fe5e1e6a113b5a202416d191b1b75b877c941f"
SPLIT = "0887b21ad76890c530a6bd428cbe4ce7085d501d0639997dc0e48164ba81a74c"
SOURCE = "0e2a75ba924cc167b47f4c89fbec95550b6b8a7250d0edfa91fc66b3358b8140"
RELEASE_IMPLEMENTATION = "a63ec000bc9a148474dccb5368405721536de34af088311889b99fa0ee876b81"
MANIFEST = "129d78dbe6cffcc112e2e56ec74a7d7a7988649ad9c4ded8c8872cf0283cbeaa"
REFERENCE = "144b18f97b0e25308634ef36d0795991d9437496f514d0cff976df42aa05d15b"
ALEXNET = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
PLAN_SHA256 = {
    1: "26706b6fe4bae64367e3da0b8e4d9045f15f51df3be8b8716b1605b1059d691c",
    2: "6e281b7669e86ce22888cf0fbd816223c80011211947148b5d48e9ba85ce03a1",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_dataset(dataset):
    verify(dataset / "manifest.json", MANIFEST)
    verify(dataset / "reference.npz", REFERENCE)
    data = read_json(dataset / "manifest.json")
    frames = data["frames"]
    if (data["scene"] != "Re10k-1" or data["split_hash"] != SPLIT
            or Counter(f["split"] for f in frames) != {"train": 10, "test": 35}
            or len({f["id"] for f in frames}) != len(frames)
            or len({f["image"] for f in frames}) != len(frames)):
        raise ValueError("Unexpected Re10k-1 scene or split")
    for frame in frames:
        path = (dataset / frame["image"]).resolve(strict=True)
        if not path.is_relative_to(dataset):
            raise ValueError(f"Invalid frame path: {path}")
        verify(path, frame["sha256"])
    print("Re10k-1 dataset verified: 10 train / 35 test; 45 image hashes and reference match")


def read_plan(path, round_index, expected_parent):
    verify(path, PLAN_SHA256[round_index])
    plan = read_json(path)
    chosen = plan["chosen"]
    if (plan["round"] != round_index or plan["parent_checkpoint_sha256"] != expected_parent
            or not isinstance(chosen, list) or not all(isinstance(name, str) for name in chosen)
            or len(chosen) != 8 or len(set(chosen)) != 8):
        raise ValueError(f"Original warp_gated round {round_index} plan did not validate: {path}")
    return plan, PLAN_SHA256[round_index]


def run(args, dataset, checkpoint, scene, plans):
    output = args.output.resolve()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import torch
    from p4.common import source_version, write_json
    from p4.train import cuda_dependencies
    from scripts import part3_progressive as progressive

    if torch.__version__ != "2.6.0+cu124":
        raise ValueError(f"Expected torch 2.6.0+cu124, found {torch.__version__}")
    cuda_dependencies()
    version = source_version()
    if version["package_source_sha256"] != SOURCE:
        raise ValueError("The p4 package does not match the archived training source")
    if progressive._implementation_sha256() != RELEASE_IMPLEMENTATION:
        raise ValueError("The closed-loop implementation differs from the replay release")
    verify(Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth", ALEXNET)
    cameras = progressive.training_cameras(dataset, scene)
    for round_index, (plan, _) in plans.items():
        candidates = progressive.progressive_candidates(cameras, round_index)
        if set(plan["chosen"]) - {candidate.camera.name for candidate in candidates}:
            raise ValueError(f"Original round {round_index} plan uses unknown cameras")

    receipt = {"package_source_sha256": SOURCE, "implementation_sha256": RELEASE_IMPLEMENTATION,
               "checkpoint_sha256": M0, "initializer_sha256": SCENE,
               "manifest_sha256": MANIFEST, "reference_sha256": REFERENCE,
               "plans_sha256": [plans[index][1] for index in (1, 2)]}
    receipt_path = output / "replay_receipt.json"
    if output.exists() and (not receipt_path.is_file() or read_json(receipt_path) != receipt):
        raise ValueError(f"Output already exists with different or missing provenance: {output}")
    write_json(receipt_path, receipt)
    m0_receipt = output / "m0.json"
    write_json(m0_receipt, {"dataset": str(dataset), "initializer": str(scene),
                            "checkpoint": str(checkpoint), "checkpoint_sha256": M0})

    native_round_plan = progressive._round_plan

    def replay_plan(model, cameras, stage, round_index, count):
        original, original_sha256 = plans[round_index]
        replay = {"policy": "replay_original_warp_gated_targets", "round": round_index,
                  "parent_checkpoint_sha256": model.checkpoint_sha256,
                  "original_plan_sha256": original_sha256,
                  "original_parent_checkpoint_sha256": original["parent_checkpoint_sha256"],
                  "chosen": original["chosen"], "candidates": [], "planning_seconds": 0.0}
        plan_path = stage / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != replay:
                raise ValueError(f"Resumed plan differs from verified replay: {plan_path}")
        else:
            write_json(plan_path, replay)
        return native_round_plan(model, cameras, stage, round_index, count)

    previous_args = sys.argv[1:]
    progressive._round_plan = replay_plan
    try:
        sys.argv[1:] = ["--supplemental", str(m0_receipt), "--output", str(output),
                        "--arms", "warp_only", "--views", "8", "--steps", "3000",
                        "--seed", "42", "--synthetic-weight", "0.4", "--keep-checkpoints", "all"]
        progressive.main()
    finally:
        sys.argv[1:] = previous_args
        progressive._round_plan = native_round_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO / "data/part2_sparse/Re10k-1")
    parser.add_argument("--original", type=Path, default=REPO / "inputs/original",
                        help="Directory containing the archived checkpoint and initializer")
    parser.add_argument("--checkpoint", type=Path, help="Override the archived 7k checkpoint path")
    parser.add_argument("--initializer", type=Path, help="Override the archived scene.npz path")
    parser.add_argument("--output", type=Path, default=REPO / "runs/re10k_da3_warp_only")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dataset-only", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    verify_dataset(dataset)
    if args.dataset_only:
        return
    original = args.original.resolve()
    checkpoint = (args.checkpoint or original / "step_007000.pt").resolve()
    scene = (args.initializer or original / "scene.npz").resolve()
    assets = (checkpoint, scene)
    missing = [str(path) for path in assets if not path.is_file() or not os.access(path, os.R_OK)]
    if missing:
        raise SystemExit("Waiting for the original Re10k DA3 assets:\n" + "\n".join(missing))
    verify(checkpoint, M0)
    verify(scene, SCENE)
    plans = {index: read_plan(EXPERIMENT / f"round{index}-plan.json", index, parent)
             for index, parent in ((1, M0), (2, R1_GATED))}
    print("Original DA3 assets verified. Both rounds have eight recorded projection targets.")
    if args.run:
        run(args, dataset, checkpoint, scene, plans)


if __name__ == "__main__":
    main()
