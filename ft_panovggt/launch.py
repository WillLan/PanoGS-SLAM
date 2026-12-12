"""Launch PanoVGGT fine-tuning with the official trainer on our ERP datasets.

    PANOVGGT_ROOT=/path/PanoVGGT torchrun --standalone --nproc_per_node 2 \
        ft_panovggt/launch.py --config ft_panovggt/config/pano_ft.yaml [key=value ...]

Adds two things around the official ``Trainer``: offline W&B (TensorBoard
scalars synced) on rank 0, and a depth "RGB | GT | prediction | error" panel
every ``visualization.interval`` steps saved under ``<out>/<exp>/visualizations``
and logged to W&B as ``diagnostics/depth_pred_gt_error``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ft_panovggt.bootstrap import setup_panovggt  # noqa: E402

setup_panovggt()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from trainer import Trainer  # noqa: E402  (PanoVGGT/training/trainer.py)


def _colorize(values, vmin, vmax):
    import matplotlib

    norm = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return (matplotlib.colormaps["turbo"](norm)[..., :3] * 255).astype(np.uint8)


def depth_panel(image, gt, pred, valid):
    scale = float(np.median(gt[valid]) / max(np.median(pred[valid]), 1e-6)) if valid.any() else 1.0
    pred = pred * scale
    lo, hi = np.percentile(gt[valid], [2, 98]) if valid.any() else (0.1, 1.0)
    lo, hi = np.log(max(lo, 1e-3)), np.log(max(hi, 1e-3))
    gt_vis = _colorize(np.log(np.maximum(gt, 1e-3)), lo, hi)
    gt_vis[~valid] = 0
    pred_vis = _colorize(np.log(np.maximum(pred, 1e-3)), lo, hi)
    err = np.where(valid, np.abs(pred - gt) / np.maximum(gt, 1e-6), 0.0)
    err_vis = _colorize(err, 0.0, 0.3)
    err_vis[~valid] = 0
    rgb = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    return np.concatenate([np.concatenate([rgb, gt_vis], 1), np.concatenate([pred_vis, err_vis], 1)], 0)


def install_visualization(cfg) -> None:
    interval = int(cfg.get("visualization", {}).get("interval", 500))
    out_dir = Path(cfg.checkpoint.save_dir).parent / "visualizations"
    original_step = Trainer._step

    def _step(self, batch, model, phase, loss_meters):
        step = self.steps[phase]
        if phase != "train" or self.rank != 0 or interval <= 0 or step % interval != 0:
            return original_step(self, batch, model, phase, loss_meters)
        y_hat = model(images=batch["images"])
        loss_dict = self.loss(y_hat, batch)
        log_data = {**y_hat, **loss_dict, **batch}
        self._update_and_log_scalars(log_data, phase, step, loss_meters)
        try:
            with torch.no_grad():
                image = batch["images"][0, 0].float().permute(1, 2, 0).cpu().numpy()
                gt = batch["depths"][0, 0].float().cpu().numpy()
                valid = batch["point_masks"][0, 0].bool().cpu().numpy() & (gt > 0)
                if y_hat.get("depth") is not None:
                    pred = y_hat["depth"][0, 0].float().squeeze(-1).cpu().numpy()
                else:
                    pred = y_hat["local_points"][0, 0].float().norm(dim=-1).cpu().numpy()
                panel = depth_panel(image, gt, pred, valid)
                out_dir.mkdir(parents=True, exist_ok=True)
                import cv2

                cv2.imwrite(str(out_dir / f"depth_pred_gt_error_{step:07d}.png"), panel[:, :, ::-1])
                import wandb

                if wandb.run is not None:
                    wandb.log({"diagnostics/depth_pred_gt_error": wandb.Image(panel, caption=str(batch["seq_name"][0]))})
        except Exception as exc:  # diagnostics must never stop training
            print(f"[vis] skipped: {exc}", flush=True)
        self.steps[phase] += 1
        return loss_dict

    Trainer._step = _step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    OmegaConf.resolve(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        import wandb

        out = Path(cfg.checkpoint.save_dir).parent
        out.mkdir(parents=True, exist_ok=True)
        wandb.init(
            project=str(cfg.get("wandb", {}).get("project", "panogs-panovggt-ft")),
            name=str(cfg.exp_name),
            dir=str(out),
            mode=str(cfg.get("wandb", {}).get("mode", "offline")),
            sync_tensorboard=True,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    install_visualization(cfg)
    trainer = Trainer(**cfg)
    trainer.run()


if __name__ == "__main__":
    main()
