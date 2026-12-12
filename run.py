"""Run PanoGS-SLAM from the repository root."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from scripts.download_weights import verify
from system.pano_droid_gs_slam import (
    PanoDroidGSSlamSystem, _configure_cpu_threading, load_config,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/slam.yaml"))
    parser.add_argument("--input", type=Path, help="Dataset root or directory of unposed ERP frames")
    parser.add_argument("--scene", help="Scene name within the selected benchmark")
    parser.add_argument("--split")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--capture", action="store_true", help="Save per-window Gaussians and keyframe poses")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dataset = cfg["Dataset"]
    if args.input:
        dataset["dataset_path"] = str(args.input.resolve())
    if args.scene:
        dataset["scene"] = args.scene
        dataset.pop("end", None)
    if args.split:
        dataset["split"] = args.split
    if not Path(dataset["dataset_path"]).is_dir():
        parser.error("Missing input directory. Pass --input or set Dataset.dataset_path.")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the Gaussian renderer")
    verify(Path("weights"))
    args.output.mkdir(parents=True, exist_ok=False)
    cfg["Results"]["save_dir"] = str(args.output.resolve())
    cfg["WeightsAndBiases"].update(mode=args.wandb_mode, run_name=args.output.name)
    (args.output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    _configure_cpu_threading(cfg)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    slam = PanoDroidGSSlamSystem(cfg)
    if args.capture:
        from visualization.capture import enable_capture

        enable_capture(slam.spherical_selfi_global_backend, args.output / "snapshots")
    result = slam.run(max_frames=args.max_frames)
    report = {k: result.get(k) for k in (
        "frames", "anchors", "final_all_frames_ate_rmse", "heldout_image_metrics"
    )}
    gate = args.output / "keyframe_gate.json"
    if gate.is_file():
        report["selected_keyframes"] = json.loads(gate.read_text())["keyframes"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
