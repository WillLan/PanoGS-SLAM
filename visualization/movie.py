"""Render a cutaway of the evolving Gaussian map using its learned DC colors."""

import argparse
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from gsplat360 import rasterization

from system.pano_droid_gs_slam import iter_sequence_frames, load_config


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def unit(v):
    return v / np.linalg.norm(v)


def view(center, distance, yaw, elevation):
    eye = center + distance * np.array([
        math.cos(elevation) * math.sin(yaw), -math.sin(elevation),
        -math.cos(elevation) * math.cos(yaw),
    ])
    forward = unit(center - eye)
    right = unit(np.cross([0., 1., 0.], forward))
    basis = np.stack([right, np.cross(forward, right), forward])
    matrix = np.eye(4)
    matrix[:3, :3] = basis
    matrix[:3, 3] = -basis @ eye
    return matrix


def project(points, matrix, K):
    xyz = (points @ matrix[:3, :3].T + matrix[:3, 3]) @ K.T
    return np.round(xyz[:, :2] / xyz[:, 2:]).astype(np.int32)


def camera_overlay(image, poses, matrix, K, size):
    xyz = poses[:, :3, 3]
    path = project(xyz, matrix, K)
    for color, thick in [((11, 31, 37), 9), ((99, 255, 219), 5)]:
        cv2.polylines(image, [path], False, color, thick, cv2.LINE_AA)
    for p in path[:-1:3]:
        cv2.circle(image, p, 4, (229, 255, 248), -1, cv2.LINE_AA)
    center = tuple(path[-1])
    camera = poses[-1, :3, :3]
    radius = int(np.clip(K[0, 0] * size / (matrix[2, :3] @ xyz[-1] + matrix[2, 3]), 19, 31))
    cv2.circle(image, center, radius + 3, (32, 21, 18), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (133, 62, 25), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (255, 181, 84), 3, cv2.LINE_AA)

    # Orthographic projection of meridians and parallels on the visible hemisphere.
    t = np.linspace(0, 2 * np.pi, 129)
    x, y = np.cos(t), np.sin(t)
    curves = [np.stack([x * np.cos(a), y, x * np.sin(a)], 1)
              for a in np.arange(4) * np.pi / 4]
    for h in (-.52, 0., .52):
        r = math.sqrt(1 - h * h)
        curves.append(np.stack([r * x, np.full_like(x, h), r * y], 1))
    for curve in curves:
        local = curve @ camera.T @ matrix[:3, :3].T
        pixels = np.rint(path[-1] + radius * local[:, :2]).astype(np.int32)
        visible = local[:, 2] <= 0
        boundaries = np.flatnonzero(visible[:-1] != visible[1:]) + 1
        for start, stop in zip([0, *boundaries], [*boundaries, len(pixels)]):
            strip = pixels[start:stop]
            if len(strip) > 1 and visible[start]:
                cv2.polylines(image, [strip], False, (255, 198, 109), 2, cv2.LINE_AA)


@torch.no_grad()
def movie(args):
    root = args.snapshots
    paths = sorted(root.glob("*.pt"))
    if not paths or args.frames < 2:
        raise ValueError("Provide map snapshots and at least two output frames")
    final = load(paths[-1])
    W, H = 1600, 900
    K = np.array([[1350., 0., W * .55], [0., 1350., H * .49], [0., 0., 1.]])
    room = args.scene == "room"
    focus = np.array([.0, .18, -.15]) if room else np.array([-4., -1.35, 0.])
    distance = args.distance or (24.5 if room else 29.5)
    radius = args.radius or (10.8 if room else 13.)
    ceiling = args.ceiling if args.ceiling is not None else (-1.8 if room else -6.)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 19)
    strong = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    progress = np.array([int(load(p)["frame"]) for p in paths])
    cfg = load_config(args.config)
    if args.preview:
        cfg["Dataset"]["begin"] = int(progress[-1])
    images = iter(iter_sequence_frames(cfg))
    source = next(images)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda").contiguous()
    bg = np.array([14, 22, 31])
    background = tensor(bg / 255.)[None]
    n, orbit = args.frames, 96
    if not args.preview:
        writer = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-threads", "3", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(args.output),
        ], stdin=subprocess.PIPE)
    previous = None
    for i in ([n + 24] if args.preview else range(n + orbit)):
        fraction = min(1., i / (n - 1))
        frame = round((1 - fraction) * progress[0] + fraction * progress[-1])
        index = max(0, np.searchsorted(progress, frame, side="right") - 1)
        if index != previous:
            data = final if index == len(paths) - 1 else load(paths[index])
            xyz = data["xyz"].numpy()
            keep = ((np.linalg.norm(xyz - focus, axis=1) < radius)
                    & (xyz[:, 1] > ceiling) & (data["scaling"].max(1).values.numpy() < .5))
            params = [tensor(data[k][keep]) for k in ("xyz", "rotation", "scaling", "opacity", "features")]
            params[3] = params[3].flatten()
            params[4] = params[4].clamp(0, 1)
            previous = index
        while source.frame_id < frame:
            source = next(images)
        turn = max(0., (i - n) / orbit)
        start = args.yaw if args.yaw is not None else (.7 if room else -.75)
        yaw = start + fraction * .68 + turn * .64
        matrix = view(focus, distance - 1.3 * math.sin(fraction * math.pi), yaw, args.elevation)
        result = rasterization(*params, tensor(matrix)[None], tensor(K)[None], W, H,
                               packed=False, backgrounds=background, camera_model="pinhole")
        rgb = (result[0][0, :, :, :3].clamp(0, 1) * 255).byte().cpu().numpy().copy()
        poses = data["c2w"].numpy()[np.argsort(data["frame_ids"])]
        camera_overlay(rgb, poses, matrix, K, distance * .016)
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rounded_rectangle((26, 26, 313, 138), radius=13, fill=(8, 18, 26, 226))
        draw.text((46, 38), f"FRAME  {frame + 1:03d} / {progress[-1] + 1:03d}", font=strong, fill="white")
        draw.text((46, 76), f"{len(xyz):,}  GAUSSIANS", font=font, fill="#8af4d7")
        draw.text((46, 104), f"MAP THROUGH  {int(progress[index]) + 1:03d}", font=font, fill="#bdccd3")
        erp = (source.image.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        draw.rounded_rectangle((26, H - 279, 452, H - 26), radius=12,
                               fill=(7, 15, 23, 255), outline=(119, 149, 159), width=1)
        canvas.paste(Image.fromarray(erp).resize((410, 205), Image.Resampling.LANCZOS), (34, H - 239))
        draw.text((40, H - 272), "360° INPUT   /   ERP", font=font, fill="white")
        draw.rounded_rectangle((W-321, H-67, W-26, H-26), radius=12, fill=(7,15,23,224))
        draw.text((W-301, H-59), "ACCELERATED  /  CUTAWAY", font=font, fill="#bdccd3")
        if args.preview:
            canvas.resize((880, 495)).save(args.output)
            return
        if i == n - 1:
            canvas.save(args.output.with_suffix(".jpg"), quality=94)
        writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", choices=["room", "outdoor"], default="room")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--distance", type=float)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--ceiling", type=float)
    parser.add_argument("--yaw", type=float)
    parser.add_argument("--elevation", type=float, default=.86)
    parser.add_argument("--frames", type=int, default=330)
    movie(parser.parse_args())
