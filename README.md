# PanoGS-SLAM

**Globally Consistent 3D Gaussian SLAM for Panoramic Streams** · AAAI 2027

Boyang Lan, Wenhao Zhang, Lai Jiang, Yichen Guo, Fei Li, Sixuan Dong, Yufeng Wang, Mai Xu · Beihang University

[Project page](https://willlan.github.io/PanoGS-SLAM/) · [Paper PDF](docs/assets/paper.pdf) · [Mapping replay](docs/assets/barbershop.mp4) · [Training](TRAINING.md) · [Release checks](VALIDATION.md)

[![Gaussian map of the Barbershop scene with estimated poses and a panoramic input](docs/assets/barbershop.jpg)](docs/assets/barbershop.mp4)

PanoGS-SLAM estimates a moving camera's trajectory and builds a 3D Gaussian map directly from a sequence of unposed 360° panoramas. The frontend refines overlapping windows in spherical coordinates. The backend aligns submaps and corrects accumulated drift.

### Implementation scope

This repository contains the updated implementation. The paper describes dense correspondences, joint refinement of poses, matched-point depths and per-frame depth scales, three refinement passes and a window graph. Here the fine-tuned PanoVGGT backbone feeds a Gaussian head and a six-step voxel refiner. SuperPoint and SphereGlue provide sparse matches. Spherical track bundle adjustment jointly updates poses, frame scales and inverse depths. The backend uses two-frame rendered-map alignment, an AMB3R submap graph, long-context constraints, bag-of-words loop retrieval and asynchronous photometric optimization. Paper tables refer to the published method. The provided loop vocabulary uses images from OB3D and RaR. See [validation](VALIDATION.md) for separate run comparisons.

## Installation

Run all commands from this repository root. The reference environment uses Linux, Python 3.11, PyTorch 2.11 with CUDA 12.8, a compatible CUDA toolkit and compiler, and one 24 GB NVIDIA GPU. Memory use depends on the scene. Install Git and FFmpeg with libx264. The optional replay renderer also uses DejaVu Sans and DejaVu Sans Mono.

Review [third-party terms](THIRD_PARTY.md) before fetching external components. Use an isolated environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/external.sh
MAX_JOBS=4 python -m pip install --no-build-isolation ./external/gsplat360
```

The setup script pins external source revisions. The Gaussian rasterizer compiles CUDA kernels. The matcher uses Torch Geometric with a PyTorch KNN implementation.

## Checkpoints

Set `PANOGS_WEIGHTS_REPO` to the model repository ID before running the commands below. The project model repository contains a single fine-tuned backbone, its YAML, an adapter, the Gaussian head, voxel refiner, sky head and retrieval vocabulary. Obtain the restricted SuperPoint parameters from [LightGlue](https://github.com/cvg/LightGlue#license) if the terms permit your use.

```bash
mkdir -p external/LightGlue/weights
curl -fL https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth \
  -o external/LightGlue/weights/superpoint_v1.pth
python scripts/download_weights.py --repo "$PANOGS_WEIGHTS_REPO"
python scripts/download_weights.py --check
```

For offline installation, replace `--repo "$PANOGS_WEIGHTS_REPO"` with `--source /path/to/model-repository` and pre-place the external weights in `weights/` using the names in the manifest. SphereGlue comes from a separate pinned [model revision](https://huggingface.co/vismatch/superpoint-sphereglue/tree/8cf82a6b7c13871595a938bdcbb761fbc8756ff3). The installer checks file size and SHA-256 against [weights.json](weights.json) and refuses to replace mismatched files. TorchVision and LPIPS may fetch their standard weights on first use.

## Run a sequence

Use lexicographically ordered, zero-padded RGB JPEG or PNG frames in a single directory. Provide 2:1 equirectangular images, with consistent orientation across frames. The released configuration processes them at 1008 × 504. Use a new output directory for each run.

```bash
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
python run.py --config configs/erp.yaml --input /path/to/frames --output outputs/my-scene
```

Use `--max-frames N` for a shorter sequence. W&B logs locally in offline mode by default. The system saves the resolved configuration, keyframe decisions, local adjustment and loop logs, final trajectories, renderings, checkpoints and a summary under the output directory. Without pose references, trajectory error is unavailable. Use `keyframe_gate.json` for the number and identity of selected keyframes.

### Evaluation

Supply the original dataset layouts under `datasets/` or use `--input` to override the dataset root. Preserve the accompanying camera files and masks.

| Config | Default scene | Input under the dataset root | Pose reference |
| --- | --- | --- | --- |
| [slam.yaml](configs/slam.yaml) | Barbershop | `OB3D/barbershop/Egocentric/images` and `cameras` | Synthetic |
| [rar.yaml](configs/rar.yaml) | O_lion | `RAR_pano/O_lion/images` and `reconstruction.json` | OpenSfM pseudo-ground truth |
| [holo360d.yaml](configs/holo360d.yaml) | Indoor_007 | `Holo360D/raw/test/Indoor_007` | LiDAR SLAM |

```bash
python run.py --config configs/slam.yaml --output outputs/barbershop --capture
python run.py --config configs/rar.yaml --output outputs/lion --capture
python run.py --config configs/holo360d.yaml --output outputs/indoor007
```

Pass `--scene` to select a different scene and clear the preset end frame. Use `--split` for splits such as Egocentric or Non-Egocentric. The benchmark presets reserve processing indices 4, 12, 20, … for held-out image metrics. Those views are excluded from Gaussian creation and photometric optimization. Report `heldout_image_metrics.heldout` separately from all-frame scores. Evaluation poses do not drive the SLAM estimates.

### Replay

The optional `--capture` flag records map state and camera poses at window boundaries and after finalization. Allow extra disk space. Keep the input data accessible when rendering.

```bash
python -m visualization.movie outputs/barbershop/snapshots outputs/barbershop/config.yaml outputs/barbershop.mp4
python -m visualization.movie outputs/lion/snapshots outputs/lion/config.yaml outputs/lion.mp4 --scene outdoor --frames 450
```

The clips use an external camera, a cutaway of the estimated Gaussians with DC colors, and the original input panorama at lower left. The overlay distinguishes the current input index from the last mapped keyframe. Use `--preview` with a JPEG output and adjust `--distance`, `--radius`, `--ceiling`, `--elevation` and `--yaw` to frame another scene. The camera presets target the two example scenes. Playback is accelerated.

## Tests and citation

```bash
python -m pytest -q
python scripts/compare_runs.py outputs/reference outputs/candidate
```

The unit tests use synthetic data. The comparison command expects two completed benchmark runs and reports differences in keyframe selection, window composition, matching factors, loop decisions, graph structure, metrics and trajectories.

```bibtex
@inproceedings{lan2027panogsslam,
  title = {{PanoGS-SLAM}: Globally Consistent 3D Gaussian SLAM for Panoramic Streams},
  author = {Lan, Boyang and Zhang, Wenhao and Jiang, Lai and Guo, Yichen and Li, Fei and Dong, Sixuan and Wang, Yufeng and Xu, Mai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

Original code is released under [Apache-2.0](LICENSE). Review [third-party notices](THIRD_PARTY.md) for weights, data and media.
