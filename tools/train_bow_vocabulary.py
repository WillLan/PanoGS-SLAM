#!/usr/bin/env python
"""Train the panoramic bag-of-words vocabulary for loop closure.

SuperPoint descriptors are extracted from equirectangular (ERP) images with
exactly the external LightGlue SuperPoint wrapper used by the SphereGlue local
BA (same checkpoint, NMS radius, detection threshold and border removal), so
the words match the keypoints the runtime exports for loop retrieval.  A
hierarchical k-means tree (default k=10, L=4, i.e. <= 10^4 words) and DBoW2
IDF weights are written to a compact ``.npz``.

Example (one GPU)::

    CUDA_VISIBLE_DEVICES=3 python tools/train_bow_vocabulary.py \\
        --config configs/slam.yaml \\
        --images datasets/RAR_pano \\
        --max-images 3000 \\
        --output artifacts/bow/superpoint_erp504_k10_l4.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.spherical_selfi.bow_place_recognition import BowVocabulary  # noqa: E402
from models.sphereglue_local_ba import load_external_superpoint  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(roots: list[str], *, exclude: list[str]) -> list[Path]:
    images: list[Path] = []
    for value in roots:
        path = Path(value).expanduser()
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(item for item in path.rglob("*") if item.is_file())
        else:
            candidates = sorted(Path(item) for item in Path().glob(value))
        for item in candidates:
            if item.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            text = str(item).lower()
            if any(token.lower() in text for token in exclude):
                continue
            images.append(item)
    return images


def _load_erp(path: Path, height: int, width: int) -> torch.Tensor:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[0] != height or image.shape[1] != width:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


def _matching_config(args: argparse.Namespace) -> dict:
    config: dict = {}
    if args.config:
        from system.pano_droid_gs_slam import load_config

        resolved = load_config(Path(args.config))
        config = dict(
            resolved.get("SphericalSelfiRuntime", {})
            .get("local_ba", {})
            .get("matching", {})
            or {}
        )
    if args.lightglue_repo:
        config["lightglue_repo"] = args.lightglue_repo
    if args.superpoint_checkpoint:
        config["superpoint_checkpoint"] = args.superpoint_checkpoint
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", required=True, help="ERP image files, directories (recursive) or globs")
    parser.add_argument("--exclude", nargs="*", default=["depth", "mask", "normal", "sky"], help="skip paths containing these substrings")
    parser.add_argument("--config", default=None, help="project config providing SphericalSelfiRuntime.local_ba.matching")
    parser.add_argument("--lightglue-repo", default=None)
    parser.add_argument("--superpoint-checkpoint", default=None)
    parser.add_argument("--height", type=int, default=504)
    parser.add_argument("--width", type=int, default=1008)
    parser.add_argument("--max-images", type=int, default=3000)
    parser.add_argument("--max-keypoints", type=int, default=None, help="per image; default matching.num_queries (1024)")
    parser.add_argument("--max-train-descriptors", type=int, default=1_000_000)
    parser.add_argument("--branching", type=int, default=10)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--kmeans-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="SuperPoint device")
    parser.add_argument("--kmeans-device", default="cpu", help="k-means device (CPU is safe on shared GPUs)")
    parser.add_argument("--descriptor-cache", default=None, help="optional .pt cache of extracted descriptors")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    images = _collect_images(args.images, exclude=list(args.exclude or []))
    if not images:
        raise SystemExit("No ERP images found")
    rng = random.Random(int(args.seed))
    if len(images) > int(args.max_images):
        images = sorted(rng.sample(images, int(args.max_images)))
    matching = _matching_config(args)
    max_keypoints = int(args.max_keypoints or matching.get("num_queries", 1024))
    extractor_keypoints = max(
        max_keypoints, int(matching.get("extractor_max_keypoints", 2 * max_keypoints))
    )
    device = torch.device(args.device)
    superpoint, provenance = load_external_superpoint(matching, max_num_keypoints=extractor_keypoints)
    superpoint = superpoint.to(device).eval()
    print(f"[bow] {len(images)} images, {max_keypoints} keypoints/image, device={device}", flush=True)

    descriptor_parts: list[torch.Tensor] = []
    image_parts: list[torch.Tensor] = []
    extract_start = time.perf_counter()
    cache = Path(args.descriptor_cache) if args.descriptor_cache else None
    if cache is not None and cache.is_file():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        descriptor_parts, image_parts = [payload["descriptors"]], [payload["image_index"]]
        print(f"[bow] loaded descriptor cache {cache}", flush=True)
        images = images[: int(payload["image_index"].max()) + 1]
    with torch.no_grad():
        for index, path in enumerate(images if not descriptor_parts else []):
            image = _load_erp(path, int(args.height), int(args.width)).to(device)
            features = superpoint.extract(image, resize=None)
            descriptors = features["descriptors"][0].float()
            scores = features["keypoint_scores"][0].float()
            if int(descriptors.shape[0]) > max_keypoints:
                keep = torch.topk(scores, k=max_keypoints, sorted=True).indices
                descriptors = descriptors[keep]
            descriptor_parts.append(descriptors.half().cpu())
            image_parts.append(torch.full((int(descriptors.shape[0]),), index, dtype=torch.int32))
            if (index + 1) % 200 == 0:
                rate = (index + 1) / max(time.perf_counter() - extract_start, 1.0e-6)
                print(f"[bow] extracted {index + 1}/{len(images)} images ({rate:.1f} img/s)", flush=True)
    if cache is not None and not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"descriptors": torch.cat(descriptor_parts), "image_index": torch.cat(image_parts)},
            cache,
        )
    descriptors = torch.cat(descriptor_parts).float()
    image_index = torch.cat(image_parts).long()
    extract_seconds = time.perf_counter() - extract_start
    print(f"[bow] {int(descriptors.shape[0])} descriptors in {extract_seconds:.1f}s", flush=True)

    generator = torch.Generator().manual_seed(int(args.seed))
    if int(descriptors.shape[0]) > int(args.max_train_descriptors):
        selection = torch.randperm(int(descriptors.shape[0]), generator=generator)[: int(args.max_train_descriptors)]
        training = descriptors[selection]
    else:
        training = descriptors
    train_start = time.perf_counter()
    del superpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vocabulary = BowVocabulary.train(
        training.to(torch.device(args.kmeans_device)),
        branching=int(args.branching),
        depth=int(args.depth),
        iterations=int(args.kmeans_iterations),
        seed=int(args.seed),
        idf_descriptors=descriptors,
        idf_image_index=image_index,
        metadata={
            "descriptor": "superpoint_lightglue",
            "erp_height": int(args.height),
            "erp_width": int(args.width),
            "keypoints_per_image": max_keypoints,
            "images": len(images),
            "image_roots": [str(value) for value in args.images],
            **{key: str(value) for key, value in provenance.items()},
        },
        log=lambda message: print(f"[bow] {message}", flush=True),
    )
    train_seconds = time.perf_counter() - train_start
    vocabulary.metadata.update(
        {
            "extract_seconds": round(extract_seconds, 2),
            "train_seconds": round(train_seconds, 2),
        }
    )
    output = vocabulary.save(args.output)
    idf = vocabulary.word_idf.numpy()
    print(
        f"[bow] saved {output} ({output.stat().st_size / 1.0e6:.1f} MB): "
        f"{vocabulary.num_words} words, idf mean {float(np.mean(idf)):.2f}, "
        f"train {train_seconds:.1f}s, total {time.perf_counter() - start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
