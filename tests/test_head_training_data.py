"""Gaussian head / refiner retraining data: split file, manifest builder, Omni360Scene.

No real data: the split file is checked statically, the builder / convention tools through
their pure functions, and the dataset classes on tiny synthetic samples in a subprocess with
a stub Wid3R tree (keeps sys.modules clean, as in test_wid3r_adapter_v2.py).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "configs" / "data_splits" / "head_refiner_training_v1.yaml"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_head_training_manifests import (  # noqa: E402
    assign_omni360_split,
    check_no_forbidden,
    check_split_file,
    forbidden_names,
    frame_stats,
    load_split,
)
from tools.check_training_data_conventions import erp_rays, pair_error  # noqa: E402

HOLO_TEST = {"Indoor_001", "Indoor_002", "Indoor_007", "Indoor_008", "Indoor_009", "Indoor_015",
             "Indoor_016", "Indoor_018", "Indoor_041", "Indoor_044", "Indoor_048", "Indoor_053",
             "Outdoor_001", "Outdoor_004", "Outdoor_009", "Outdoor_019"}
OB3D = {"archiviz-flat", "barbershop", "bistro", "classroom", "emerald-square", "fisher-hut",
        "lone-monk", "pavillion", "restroom", "san-miguel", "sponza", "sun-temple"}
RAR = {"I_alley", "I_avenue", "I_bridge", "I_bypath", "I_garden", "O_car", "O_lion",
       "O_statuary", "O_stone", "O_windmill"}


# ---------------------------------------------------------------------------
# Split file: evaluation scenes never in training
# ---------------------------------------------------------------------------


def test_split_file_excludes_every_evaluation_scene():
    cfg = load_split(SPLIT_FILE)
    # the forbidden list itself must cover all evaluation scenes (hard-coded here on purpose)
    assert HOLO_TEST | OB3D | RAR <= forbidden_names(cfg)
    holo = cfg["holo360d"]
    train, val = set(holo["train_scenes"]), set(holo["val_scenes"])
    assert holo["raw_split"] == "train"
    assert not train & val
    assert len(train | val) == 59
    assert not (train | val) & (HOLO_TEST | OB3D | RAR)
    assert {s for s in val if s.startswith("Indoor")} and {s for s in val if s.startswith("Outdoor")}
    assert set(cfg["omni360"]) == {"CityPark", "DTW", "NYC"}
    check_split_file(cfg)


def test_split_file_check_rejects_evaluation_scenes():
    cfg = load_split(SPLIT_FILE)
    cfg["holo360d"]["train_scenes"] = list(cfg["holo360d"]["train_scenes"]) + ["Indoor_016"]
    with pytest.raises(ValueError, match="evaluation"):
        check_split_file(cfg)
    cfg = load_split(SPLIT_FILE)
    cfg["holo360d"]["val_scenes"] = list(cfg["holo360d"]["val_scenes"]) + ["Indoor_003"]
    with pytest.raises(ValueError, match="both"):
        check_split_file(cfg)


@pytest.mark.parametrize("name, path", [
    ("Indoor_016", "Holo360D_1008x504/train/Indoor_016/rgb/0.jpg"),
    ("Indoor_003", "Holo360D_1008x504/test/Indoor_003/rgb/0.jpg"),
    ("Indoor_003", "Holo360D_1008x504/train/Outdoor_019/rgb/0.jpg"),
    ("DTW", "OB3D/sponza/Ego/images/0.png"),
    ("NYC", "RAR_pano/I_alley/0.png"),
    ("sponza", "anything.png"),
])
def test_builder_rejects_forbidden_sequences_and_paths(name, path):
    cfg = load_split(SPLIT_FILE)
    with pytest.raises(ValueError):
        check_no_forbidden(cfg, [(name, [path])])


def test_builder_accepts_training_sequences():
    cfg = load_split(SPLIT_FILE)
    check_no_forbidden(cfg, [
        ("Indoor_003", ["/data/Holo360D_1008x504/train/Indoor_003/rgb/12.5.jpg"]),
        ("DTW", ["/data/Omni360-Scene/DTW/dtw_Raw/panorama_10.png"]),
    ])


def test_written_manifests_contain_no_evaluation_scene(tmp_path):
    """Manifests on disk (when present) are checked the same way; synthetic ones here."""

    cfg = load_split(SPLIT_FILE)
    forbidden = forbidden_names(cfg)
    good = dict(source="holo360d", sequence="Indoor_003",
                frames=[dict(rgb="train/Indoor_003/rgb/0.jpg", depth="train/Indoor_003/depth/0.png", split="train")])
    bad = dict(source="holo360d", sequence="Indoor_016",
               frames=[dict(rgb="train/Indoor_016/rgb/0.jpg", depth="train/Indoor_016/depth/0.png", split="train")])
    for manifest in (good, bad):
        path = tmp_path / "holo360d" / f"{manifest['sequence']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest))
    hits = []
    for path in sorted(tmp_path.glob("*/*.json")):
        manifest = json.loads(path.read_text())
        try:
            check_no_forbidden(cfg, [(manifest["sequence"],
                                      [f[k] for f in manifest["frames"] for k in ("rgb", "depth")])])
        except ValueError:
            hits.append(manifest["sequence"])
    assert hits == ["Indoor_016"] and "Indoor_016" in forbidden


# ---------------------------------------------------------------------------
# Omni360 split assignment and frame statistics
# ---------------------------------------------------------------------------


def test_omni360_frame_interval_split_with_guard():
    n = 100
    centers = np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], 1)  # 1 m apart
    split = assign_omni360_split({"val_frame_fraction": [0.9, 1.0], "guard_radius_m": 5.5},
                                 centers, centers[:, :2])
    assert split[90:] == ["val"] * 10
    # frames 85..89 are within 5.5 m of frame 90 -> guard; earlier frames train
    assert split[85:90] == ["guard"] * 5 and split[:85] == ["train"] * 85


def test_omni360_box_split_is_spatial_and_guarded():
    xy = np.array([[0.0, 0.0], [10.0, 10.0], [10.5, 10.0], [30.0, 30.0], [50.0, 50.0]])
    centers = np.concatenate([xy, np.zeros((5, 1))], 1)
    split = assign_omni360_split({"val_box_ue_m": {"x": [9.0, 11.0], "y": [9.0, 11.0]}, "guard_radius_m": 30.0},
                                 centers, xy)
    assert split == ["guard", "val", "val", "guard", "train"]


def test_frame_stats():
    depth = np.array([[0.0, 2.0], [4.0, 1000.0]], np.float32)
    sky = np.array([[False, False], [False, True]])
    st = frame_stats(depth, sky, 0.05, 500.0)
    assert st == dict(median_depth=3.0, valid_ratio=0.5, sky_ratio=0.25)
    assert frame_stats(depth, None, 0.05, 500.0)["sky_ratio"] is None


# ---------------------------------------------------------------------------
# Pose / depth conventions
# ---------------------------------------------------------------------------


def _omni_pose_fn():
    """omni360_pose_to_c2w without importing the Wid3R-dependent module (source exec)."""

    src = (ROOT / "training" / "wid3r_pano" / "datasets.py").read_text()
    start = src.index("M_PROJECT_TO_UE = ")
    end = src.index("def read_omni360_pose_csv")
    namespace = {"np": np, "math": math}
    exec(src[start:end], namespace)  # noqa: S102 - repository source
    return namespace["omni360_pose_to_c2w"], namespace["M_PROJECT_TO_UE"]


def test_omni360_pose_to_c2w_vs_matching_dataset():
    """Equal to matching_dataset for pitch = roll = 0 (DTW / NYC); matching_dataset's pitch /
    roll signs are flipped (GT-depth reprojection on CityPark favours the negated signs)."""

    pytest.importorskip("torch")
    try:
        from frontend.pano_vggt.matching_dataset import _euler_degrees_to_c2w
    except Exception as exc:  # pragma: no cover - frontend deps missing
        pytest.skip(f"matching_dataset not importable: {exc}")
    fn, _ = _omni_pose_fn()
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y, z = rng.uniform(-5e4, 5e4, 3)
        roll, pitch, yaw = rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-180, 180)
        flat = _euler_degrees_to_c2w(x, y, z, 0.0, 0.0, yaw, scale=0.01).double().numpy()
        np.testing.assert_allclose(fn(x, y, z, 0.0, 0.0, yaw), flat, atol=1e-3)
        ref = _euler_degrees_to_c2w(x, y, z, -roll, -pitch, yaw, scale=0.01).double().numpy()
        np.testing.assert_allclose(fn(x, y, z, roll, pitch, yaw), ref, atol=1e-3)


def test_omni360_pose_axes():
    fn, m = _omni_pose_fn()
    pose = fn(100.0, 200.0, 300.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-12)
    # UE (x fwd, y right, z up) cm -> project (x right, y down, z fwd) m
    np.testing.assert_allclose(pose[:3, 3], [2.0, -3.0, 1.0])
    # yaw +90 deg (UE: turn right) maps project forward (+Z) to project +X (right)
    pose = fn(0.0, 0.0, 0.0, 0.0, 0.0, 90.0)
    np.testing.assert_allclose(pose[:3, :3] @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], atol=1e-12)
    # UE rotator semantics (project +Y is down): positive pitch looks up, positive roll lowers
    # the right side
    up = fn(0.0, 0.0, 0.0, 0.0, 30.0, 0.0)[:3, :3] @ [0.0, 0.0, 1.0]
    assert up[1] < -0.4 and abs(up[0]) < 1e-12
    right = fn(0.0, 0.0, 0.0, 30.0, 0.0, 0.0)[:3, :3] @ [1.0, 0.0, 0.0]
    assert right[1] > 0.4 and abs(right[2]) < 1e-12


def _box_room_depth(h, w, center, half=4.0):
    """Ray range from ``center`` to the walls of an axis-aligned box (project frame)."""

    rays = erp_rays(h, w)
    with np.errstate(divide="ignore"):
        t = np.where(rays > 0, (half - center) / rays, (-half - center) / rays)
    return np.min(np.where(np.isfinite(t) & (t > 0), t, np.inf), axis=-1).astype(np.float32)


def test_reprojection_error_separates_ray_from_planar_and_wrong_pose():
    h, w = 64, 128
    ci, cj = np.array([0.0, 0.0, 0.0]), np.array([1.2, 0.3, -0.8])
    di, dj = _box_room_depth(h, w, ci), _box_room_depth(h, w, cj)
    pi, pj = np.eye(4), np.eye(4)
    pi[:3, 3], pj[:3, 3] = ci, cj
    kw = dict(min_depth=0.05, max_depth=100.0)
    err_ray, n, inlier = pair_error(di, dj, pi, pj, "ray", **kw)
    assert n > 0.5 * h * w and err_ray < 0.02 and inlier > 0.8
    # data stored as cube-face planar depth: the planar hypothesis fits, ray does not
    planar = lambda d: d * np.abs(erp_rays(h, w)).max(-1)  # noqa: E731
    err_planar, _, _ = pair_error(planar(di), planar(dj), pi, pj, "cube_planar", **kw)
    err_wrong, _, _ = pair_error(planar(di), planar(dj), pi, pj, "ray", **kw)
    assert err_planar < 0.02 and err_wrong > 3 * err_planar
    # a wrong pose (mirrored translation) is clearly worse
    bad = pj.copy()
    bad[:3, 3] = -cj
    assert pair_error(di, dj, pi, bad, "ray", **kw)[0] > 5 * err_ray


# ---------------------------------------------------------------------------
# Dataset classes on synthetic samples (subprocess + stub Wid3R)
# ---------------------------------------------------------------------------


def _stub_wid3r(tmp_path: Path) -> Path:
    stub = tmp_path / "Wid3R"
    (stub / "wid3r").mkdir(parents=True)
    (stub / "cam_utils").mkdir()
    (stub / "cam_utils" / "camera.py").write_text(
        "class Spherical:\n    def __init__(self, params=None):\n        self.params = params\n"
    )
    (stub / "datasets" / "base").mkdir(parents=True)
    (stub / "datasets" / "__init__.py").write_text("")
    (stub / "datasets" / "base" / "__init__.py").write_text("")
    (stub / "datasets" / "base" / "base_dataset.py").write_text(
        "class BaseDataset:\n"
        "    def __init__(self, frame_num=2, mode='train', resolution=None, **kwargs):\n"
        "        self.frame_num = frame_num\n        self.dataset_label = 'BaseDataset'\n"
    )
    return stub


def _run(script: str) -> None:
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True,
                            timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    assert "OK" in result.stdout


def _make_omni(tmp_path: Path, cv2, h5py, *, h=12, w=24, n=10) -> Path:
    """Synthetic Omni360 tree: DTW (trajectory) and CityPark (sample points)."""

    root = tmp_path / "omni"
    (root / "poses").mkdir(parents=True)
    specs = {
        "DTW": ("dtw_Raw", "dtw_Depth", "dtw_seg_panorama", "DowntownWest_record.csv", "x,y,z,pitch,roll,yaw"),
        "CityPark": ("citypark_Raw_Part2", "citypark_Depth", "cpk_seg_panorama", "CityPark_record.csv",
                     "X,Y,Z,Roll,Pitch,Yaw"),
    }
    for scene, (raw, dep, seg, csv_name, header) in specs.items():
        for sub in (raw, dep, seg):
            (root / scene / sub).mkdir(parents=True)
        rows = [header]
        for k in range(n):
            rows.append(f"{k * 100.0},{(k % 3) * 50.0},0,0,0,{k * 10.0}")
            cv2.imwrite(str(root / scene / raw / f"panorama_{k}.png"), np.full((h, w, 4), 90, np.uint8))
            depth = np.full((h, w), 7.0, np.float32)
            depth[0] = 1000.0                      # far plane only (row 0)
            label = np.full((h, w, 4), 1, np.uint8)
            label[1, :, 3] = 3                     # semantic sky only (row 1)
            with h5py.File(root / scene / dep / f"Depth_{k}.h5", "w") as handle:
                handle["depth"] = depth
            cv2.imwrite(str(root / scene / seg / f"panorama_{k}.png"), label)
        (root / "poses" / csv_name).write_text("\n".join(rows) + "\n")
    # macOS resource-fork junk must be ignored
    (root / "DTW" / "dtw_Raw" / "._panorama_0.png").write_bytes(b"junk")
    return root


def test_omni360_scene_reads_depth_sky_poses(tmp_path):
    cv2 = pytest.importorskip("cv2")
    h5py = pytest.importorskip("h5py")
    stub = _stub_wid3r(tmp_path)
    root = _make_omni(tmp_path, cv2, h5py)
    _run(f"""
        import sys
        sys.path.insert(0, {str(ROOT)!r})
        from training.wid3r_pano.bootstrap import setup_wid3r
        setup_wid3r({str(stub)!r})
        import numpy as np
        from training.wid3r_pano.datasets import Omni360Scene
        ds = Omni360Scene({str(root)!r}, frame_num=3, mode="test", resolution=[[24, 12]], return_sky_mask=True)
        caps = {{c["name"]: c for c in ds.captures}}
        assert set(caps) == {{"DTW", "CityPark"}}, caps.keys()
        assert caps["DTW"]["temporal"] and not caps["CityPark"]["temporal"]
        assert len(caps["DTW"]["rgb"]) == 10 and caps["DTW"]["frame_ids"][:3] == ["0", "1", "2"]
        # pose: UE x (forward) cm -> project z m
        np.testing.assert_allclose(caps["DTW"]["centers"][3], [0.0, 0.0, 3.0], atol=1e-9)
        for sky_source, rows in (("union", [0, 1]), ("depth", [0]), ("semantic", [1])):
            d = Omni360Scene({str(root)!r}, scenes=["DTW"], frame_num=3, mode="test",
                             resolution=[[24, 12]], sky_source=sky_source)
            depth, sky = d._read_depth_and_sky(d.captures[0]["depth"][0])
            assert depth.shape == (12, 24) and sky.shape == (12, 24)
            assert sorted(np.flatnonzero(sky.all(axis=1))) == rows, (sky_source, sky.any(axis=1))
            assert not sky[2:].any()
            assert (depth[0] == 0).all() and (depth[2:] == 7.0).all()   # far plane never valid
        rng = np.random.default_rng(0)
        views = ds._get_views(0, (24, 12), rng)
        assert len(views) == 3
        for view in views:
            assert view["img"].shape[:2] == (12, 24) or view["img"].shape[-2:] == (12, 24)
            assert not (view["sky_mask"] & view["valid_mask"]).any()
            assert view["sky_mask"].any() and view["valid_mask"].any()
        print("OK")
    """)


def test_omni360_manifest_holdout_and_nontemporal_sampling(tmp_path):
    cv2 = pytest.importorskip("cv2")
    h5py = pytest.importorskip("h5py")
    stub = _stub_wid3r(tmp_path)
    root = _make_omni(tmp_path, cv2, h5py)
    manifests = tmp_path / "manifests"
    _run(f"""
        import json, sys
        from pathlib import Path
        sys.path.insert(0, {str(ROOT)!r})
        from training.wid3r_pano.bootstrap import setup_wid3r
        setup_wid3r({str(stub)!r})
        import numpy as np
        from training.wid3r_pano.datasets import Omni360Scene
        from tools.build_head_training_manifests import _frames, assign_omni360_split, frame_stats
        root, out = Path({str(root)!r}), Path({str(manifests)!r})
        full = Omni360Scene(root, frame_num=2, mode="test", resolution=[[24, 12]])
        for cap in full.captures:
            scene = cap["name"]
            cfg = ({{"val_frame_fraction": [0.8, 1.0], "guard_radius_m": 1.5}} if scene == "DTW"
                   else {{"val_box_ue_m": {{"x": [-1.0, 2.5], "y": [-1.0, 100.0]}}, "guard_radius_m": 0.0}})
            ue_xy = np.stack([cap["centers"][:, 2], cap["centers"][:, 0]], 1)
            split = assign_omni360_split(cfg, cap["centers"], ue_xy)
            stats = [frame_stats(*full._read_depth_and_sky(p), full.min_depth, full.max_depth) for p in cap["depth"]]
            payload = dict(source="omni360", sequence=scene, temporal=cap["temporal"],
                           frames=_frames(cap, root, stats, split))
            (out / "omni360").mkdir(parents=True, exist_ok=True)
            (out / "omni360" / f"{{scene}}.json").write_text(json.dumps(payload))
        dtw = json.loads((out / "omni360" / "DTW.json").read_text())
        assert [f["split"] for f in dtw["frames"]] == ["train"] * 7 + ["guard"] + ["val"] * 2
        f0 = dtw["frames"][0]
        assert not Path(f0["rgb"]).is_absolute() and f0["sky_ratio"] > 0 and 0 < f0["valid_ratio"] < 1
        assert abs(f0["median_depth"] - 7.0) < 1e-6
        kw = dict(scenes=["DTW", "CityPark"], manifest_root=str(out), frame_num=2, resolution=[[24, 12]])
        train = Omni360Scene(root, mode="train", rotation_aug=False, color_jitter=0.0, **kw)
        val = Omni360Scene(root, mode="test", **kw)
        tr = {{c["name"]: c["frame_ids"] for c in train.captures}}
        va = {{c["name"]: c["frame_ids"] for c in val.captures}}
        assert tr["DTW"] == [str(k) for k in range(7)] and va["DTW"] == ["8", "9"]
        # CityPark: UE x in [-1, 2.5) m -> rows 0..2 held out, non-temporal single capture
        assert va["CityPark"] == ["0", "1", "2"] and tr["CityPark"] == [str(k) for k in range(3, 10)]
        for name in tr:
            assert not set(tr[name]) & set(va[name])
        # non-temporal capture: temporal branch never used, even with temporal_prob=1
        city = Omni360Scene(root, mode="train", rotation_aug=False, color_jitter=0.0, temporal_prob=1.0,
                            **dict(kw, scenes=["CityPark"]))
        rng = np.random.default_rng(1)
        cap = city.captures[0]
        for _ in range(20):
            ids = city._sample_ids(cap, rng)
            assert len(ids) == 2 and ids[0] != ids[1]
        try:
            Omni360Scene(root, mode="train", holdout_every=4, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("manifest_root + holdout_every must raise")
        print("OK")
    """)


def test_holo360d_cache_manifest_split(tmp_path):
    cv2 = pytest.importorskip("cv2")
    stub = _stub_wid3r(tmp_path)
    cache = tmp_path / "holo_cache"
    manifests = tmp_path / "manifests" / "holo360d"
    manifests.mkdir(parents=True)
    for scene, role in (("Indoor_003", "train"), ("Indoor_010", "val")):
        (cache / "train" / scene / "rgb").mkdir(parents=True)
        (cache / "train" / scene / "depth").mkdir(parents=True)
        frames = []
        for k in range(4):
            cv2.imwrite(str(cache / "train" / scene / "rgb" / f"{k}.jpg"), np.full((8, 16, 3), 80, np.uint8))
            cv2.imwrite(str(cache / "train" / scene / "depth" / f"{k}.png"), np.full((8, 16), 3000, np.uint16))
            pose = np.eye(4)
            pose[0, 3] = 0.5 * k
            frames.append(dict(id=str(k), rgb=f"train/{scene}/rgb/{k}.jpg", depth=f"train/{scene}/depth/{k}.png",
                               c2w=pose.tolist(), median_depth=3.0, valid_ratio=1.0, sky_ratio=None, split=role))
        (manifests / f"{scene}.json").write_text(json.dumps(
            dict(source="holo360d", sequence=scene, raw_split="train", temporal=True, frames=frames)))
    _run(f"""
        import sys
        sys.path.insert(0, {str(ROOT)!r})
        from training.wid3r_pano.bootstrap import setup_wid3r
        setup_wid3r({str(stub)!r})
        import numpy as np
        from training.wid3r_pano.datasets import Holo360DCache
        kw = dict(split="train", manifest_root={str(tmp_path / 'manifests')!r}, frame_num=2, resolution=[[16, 8]])
        train = Holo360DCache({str(cache)!r}, mode="train", rotation_aug=False, color_jitter=0.0, **kw)
        val = Holo360DCache({str(cache)!r}, mode="test", **kw)
        assert [c["name"] for c in train.captures] == ["train/Indoor_003"]
        assert [c["name"] for c in val.captures] == ["train/Indoor_010"]
        assert np.isnan(train.captures[0]["sky_ratio"]).all()
        np.testing.assert_allclose(train.captures[0]["centers"][:, 0], [0, 0.5, 1.0, 1.5])
        assert abs(float(train._read_depth(train.captures[0]["depth"][0]).mean()) - 3.0) < 1e-6
        print("OK")
    """)
