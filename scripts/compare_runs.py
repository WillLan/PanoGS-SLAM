"""Compare saved SLAM decisions and numeric outputs without assuming a tolerance."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(run, name):
    return json.loads((run / f"{name}.json").read_text())


def compare(reference, candidate):
    runs = reference, candidate
    result = {}
    for name, keys in (
        ("keyframe_gate", ("frame_id", "is_keyframe", "reason")),
        ("local_ba_windows", ("window_id", "frame_ids", "matcher", "accepted", "num_factors")),
        ("loop_closure_windows", ("window_id", "method", "retrieved", "attempted", "verified", "committed")),
    ):
        rows = [read(r, name) for r in runs]
        if name == "keyframe_gate":
            rows = [d["decisions"] for d in rows]
        result[name] = {
            "lengths": list(map(len, rows)),
            "different_rows": {k: sum(a[k] != b[k] for a, b in zip(*rows)) for k in keys},
        }
    summaries = [read(r, "summary") for r in runs]
    result["graph"] = [{k: s["amb3r_backend"][k] for k in (
        "submap_nodes", "submap_edges", "optimizations")} for s in summaries]
    result["metrics"] = {k: [s[k] for s in summaries] for k in (
        "frames", "anchors", "final_all_frames_ate_rmse", "final_all_frames_mean_psnr",
        "final_all_frames_mean_ssim", "final_all_frames_mean_lpips")}
    held = [s.get("heldout_image_metrics", {}).get("heldout") for s in summaries]
    if all(held):
        result["same_heldout_frames"] = held[0]["frame_ids"] == held[1]["frame_ids"]
        result["heldout"] = {k: [d[k] for d in held] for k in (
            "count", "mean_psnr", "mean_ssim", "mean_lpips")}
    a, b = [read(r, "final_all_frames/trajectory") for r in runs]
    if a["frame_ids"] != b["frame_ids"] or a["pose_convention"] != b["pose_convention"]:
        raise ValueError("Trajectories have incompatible frames or pose conventions")
    delta = np.abs(np.array(a["predicted_c2w"]) - np.array(b["predicted_c2w"]))
    result["max_abs_c2w_difference"] = float(delta.max())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
