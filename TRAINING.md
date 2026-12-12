# Training the released components

The SLAM presets use a fine-tuned PanoVGGT backbone, a spherical adapter, a Gaussian head and a voxel-anchor refiner. The sky classifier and loop retrieval vocabulary are supplied as fixed auxiliary assets. The repository does not include the older joint matching and sky training experiments.

Use the [inference environment](README.md#installation), then install the additional training dependencies. Commands assume the repository root. Read the [data and weight terms](THIRD_PARTY.md) first.

```bash
python -m pip install -r requirements-training.txt
bash scripts/external.sh --training
export PANOVGGT_ROOT="$PWD/external/PanoVGGT"
export WID3R_ROOT="$PWD/external/Wid3R"
export OPENCV_IO_ENABLE_OPENEXR=1
export WANDB_MODE=offline
```

## Data

Obtain the original datasets separately. The adapter and backbone presets expect `datasets/PAR_Airsim360_data`, `datasets/ue58_new6` and Holo360D. The head and refiner use Holo360D training scenes and Omni360-Scene (CityPark, DTW and NYC). These sources have different access conditions. Full training requires access to all sources used in that stage.

Prepare the Holo360D cache and head/refiner split manifests. Preserve the raw files under `datasets/Holo360D/raw`. The split file [head_refiner_training_v1.yaml](configs/data_splits/head_refiner_training_v1.yaml) defines the allowed scene splits, validation regions and exclusions.

```bash
python tools/prepare_holo360d_cache.py --root datasets/Holo360D/raw --split train \
  --out datasets/Holo360D_1008x504 --width 1008 --height 504
python tools/build_head_training_manifests.py --omni-root datasets/Omni360-Scene \
  --holo-cache-root datasets/Holo360D_1008x504 --out datasets/manifests
```

## Stages

1. **Backbone**. To repeat fine-tuning, obtain the [original PanoVGGT parameters](https://huggingface.co/YijingGuo/PanoVGGT) as `weights/base_panovggt.pt`. The released backbone is checkpoint 12. Downstream configs already point at the packaged `weights/panovggt.pt`.
2. **Adapter**. Run the initial 1,500-step schedule, then the continuation. The latter resumes from `outputs/adapter_initial/checkpoints/latest.pt`. The selected adapter is step 3,750.
3. **Gaussian head**. The A2i schedule runs for 30,000 steps. The selected checkpoint is step 28,000.
4. **Voxel refiner**. The R-A2m schedule runs for 8,000 steps. The selected checkpoint is step 6,500. Inference uses six update iterations.

```bash
torchrun --standalone --nproc_per_node 2 ft_panovggt/launch.py --config ft_panovggt/config/pano_ft.yaml
python training/train_spherical_selfi_adapter.py --config configs/training/adapter_initial.yaml
python training/train_spherical_selfi_adapter.py --config configs/training/adapter.yaml
python training/train_spherical_selfi_gaussian_head.py --config configs/training/head.yaml
python training/train_spherical_voxel_anchor_refiner.py --config configs/training/refiner.yaml
```

Each downstream training preset starts from the corresponding **released** upstream files, except for the adapter continuation. For a new end-to-end training run, point `panovggt.checkpoint`, `adapter_checkpoint.path` and `stage2_checkpoint.path` in the downstream training configs at your selected artifacts. Use the same adapter file throughout. The head stores its adapter hash and the refiner checks the chain. Preserve selected checkpoints before a later validation or save replaces them. Retain local diagnostics and W&B logs. The packaged files omit training optimizer state and are intended for inference or initializing downstream stages.

## Retrieval vocabulary

The provided vocabulary uses 10,000 visual words learned from 2,749 images from OB3D and RaR. This is a transductive component of the updated SLAM pipeline. It does not affect the head/refiner training split. To train a separate vocabulary on disjoint images, use the following command and point the loop closure configuration at the resulting file for a separate experiment.

```bash
python tools/train_bow_vocabulary.py --config configs/slam.yaml \
  --images /path/to/training/panoramas --output outputs/vocabulary.npz
```

The release checks cover inference with the published checkpoints and synthetic training tests. They do not cover full retraining from raw data.
