"""Rebuttal protocol export (docs/rebuttal_baseline_protocol.md).

Every method of the rebuttal comparison writes the same layout so one
evaluator (``tools/rebuttal_eval.py``) scores all of them:

* ``trajectory_c2w.json``: estimated c2w of the input (non-held-out) frames;
* ``heldout_render_poses.json``: each held-out frame's render pose, the
  midpoint of the method's own estimates of frames i-1 and i+1 (SLERP for the
  rotation, linear for the translation; the single available neighbour at a
  sequence end);
* ``renders/<frame_id:06d>.png``: the final map rendered at those poses;
* ``depths/<frame_id:06d>.npy``: the rendered depth (float16), when available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import torch


def interpolate_c2w(first: np.ndarray, second: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """SLERP rotation / linear translation between two 4x4 c2w poses."""

    rotations = Rotation.from_matrix(np.stack([first[:3, :3], second[:3, :3]]))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Slerp([0.0, 1.0], rotations)([float(weight)]).as_matrix()[0]
    pose[:3, 3] = (1.0 - weight) * first[:3, 3] + weight * second[:3, 3]
    return pose


def heldout_render_poses(
    input_poses: Mapping[int, np.ndarray],
    heldout_ids: list[int],
) -> dict[int, np.ndarray]:
    """Render pose of every held-out frame from its input-frame neighbours."""

    poses: dict[int, np.ndarray] = {}
    for frame_id in sorted(int(value) for value in heldout_ids):
        before = input_poses.get(frame_id - 1)
        after = input_poses.get(frame_id + 1)
        if before is not None and after is not None:
            poses[frame_id] = interpolate_c2w(before, after)
        elif before is not None or after is not None:
            poses[frame_id] = np.asarray(before if before is not None else after, dtype=np.float64)
    return poses


def _pose_json(frame_ids: list[int], poses: list[np.ndarray]) -> dict:
    return {
        "pose_convention": "c2w",
        "frame_ids": [int(value) for value in frame_ids],
        "poses": [np.asarray(pose, dtype=np.float64).tolist() for pose in poses],
    }


def export_rebuttal_protocol(
    root: Path,
    pose_by_frame: Mapping[int, torch.Tensor],
    heldout_ids: list[int],
    render: Callable[[int, torch.Tensor], object],
) -> dict:
    """Write the protocol layout.

    ``render(frame_id, c2w)`` returns a CHW image in [0, 1], or a pair
    ``(image, depth)`` with an HxW / 1xHxW depth, or ``None``.
    """

    root = Path(root)
    (root / "renders").mkdir(parents=True, exist_ok=True)
    heldout = {int(value) for value in heldout_ids}
    inputs = {
        int(frame_id): pose.detach().cpu().double().numpy()
        for frame_id, pose in pose_by_frame.items()
        if int(frame_id) not in heldout
    }
    ordered = sorted(inputs)
    (root / "trajectory_c2w.json").write_text(
        json.dumps(_pose_json(ordered, [inputs[f] for f in ordered]))
    )
    render_poses = heldout_render_poses(inputs, sorted(heldout))
    ordered_heldout = sorted(render_poses)
    (root / "heldout_render_poses.json").write_text(
        json.dumps(_pose_json(ordered_heldout, [render_poses[f] for f in ordered_heldout]))
    )
    rendered = 0
    for frame_id in ordered_heldout:
        output = render(frame_id, torch.from_numpy(render_poses[frame_id]).float())
        depth = None
        if isinstance(output, tuple):
            output, depth = output
        image = output
        if image is None:
            continue
        if torch.is_tensor(depth):
            (root / "depths").mkdir(exist_ok=True)
            np.save(
                root / "depths" / f"{frame_id:06d}.npy",
                depth.detach().reshape(depth.shape[-2:]).float().cpu().numpy().astype(np.float16),
            )
        array = (image.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(array).save(root / "renders" / f"{frame_id:06d}.png")
        rendered += 1
    summary = {"input_frames": len(ordered), "heldout_frames": len(heldout), "rendered": rendered}
    (root / "export_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
