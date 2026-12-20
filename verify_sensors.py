"""Optional offline geometry and trajectory check for the 18 milestone trials.

Extract the sensor bundle into sensors/ next to this script. Run verify.py to
check the main archive first. This script needs NumPy, SciPy and OpenCV.
It reads saved segmentation masks for cups and runs handle_rgbd.locate for
fixtures. No neural network, physics simulation or hardware is started.
"""

import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from verify import check, load, local, same

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
SENSORS = ROOT / "sensors"


def check_files():
    check(SENSORS.is_dir(), "Extract the optional sensors/ folder next to verify_sensors.py.")
    manifest = SENSORS / "SHA256SUMS"
    if not manifest.is_file():
        print("No sensors/SHA256SUMS. Checking camera hashes and recorded values only.")
        return
    entries = set()
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        path = local(SENSORS, name)
        check(path not in entries, "Duplicate entry in sensor manifest: " + name)
        entries.add(path)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest.lower(),
              "Sensor file checksum mismatch: " + name)
    check(entries, "Empty sensor manifest")
    print(f"Sensor manifest: {len(entries)} files match.")


def png(path, color=False):
    # imdecode also handles paths with non-ASCII parent directories on Windows.
    flags = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    check(image is not None, "Could not decode " + str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if color else image


def trajectory(rec, sensor, cup=False):
    rows = load(rec / "trace.json")
    with np.load(sensor / "trajectory.npz", allow_pickle=False) as f:
        poses = f["qpos"]
        check(same(f["dt"].item(), 0.05), "Unexpected pose interval")
    with np.load(sensor / "actuation.npz", allow_pickle=False) as f:
        ctrl = f["ctrl"]
        check(same(f["dt"].item(), 0.001) and ctrl.shape == (len(poses)*50, 16)
              and np.isfinite(ctrl).all(), "Control shape, timing or values")
    with np.load(sensor / "init_state.npz", allow_pickle=False) as f:
        check(np.array_equal(f["qpos"], poses[0])
              and f["qvel"].shape == (poses.shape[1] - (3 if cup else 0),)
              and all(np.isfinite(f[k]).all() for k in f.files), "Initial state")
    check(poses.ndim == 2 and np.isfinite(poses).all(), "Pose data")
    if cup:
        # In these two kitchen styles the cup begins at qpos index 86 or 87.
        style = load(rec / "config.json")["style"]
        index = {4: 86, 9: 87}[style]
        check(len(rows) == len(poses) and poses.shape[1] == index + 21
              and np.array_equal(poses[:, index:index+3], [r["cup"] for r in rows]),
              "Cup pose/trace mismatch")
    else:
        # Stored poses are at t=0, 50 ms, ... while traces start at 10 or 50 ms.
        # The trace includes one final interval past the last stored pose.
        stride = 1 if load(rec / "command.json")["task"] == "fridge" else 5
        check(poses.shape[1] == 19 and len(rows) == stride * len(poses)
              and np.array_equal(poses[1:, 18], [r["angle"] for r in rows[stride-1:-1:stride]]),
              "Fixture angle/pose mismatch")
    return poses


def camera(rec, sensor, poses, cup):
    meta = load(rec / "capture.json")
    saved = load(rec / ("gate.json" if cup else "measure.json"))
    rgb = png(sensor / "input.png", color=True)
    depth = np.load(sensor / "depth.npy", allow_pickle=False)
    qpos = np.load(sensor / "qpos.npy", allow_pickle=False)
    check(depth.shape == rgb.shape[:2] == (meta["height"], meta["width"])
          and depth.dtype == np.dtype("<f4"), "Image dimensions or depth type")
    for name, arr in (("rgb", rgb), ("depth", depth), ("snapshot_qpos", qpos)):
        key = name + "_sha256"
        check(hashlib.sha256(arr.tobytes()).hexdigest() == meta[key]
              and (name == "snapshot_qpos" and not cup or saved[key] == meta[key]),
              f"{rec.name} {name} hash mismatch")
    index = round(meta["time"] / 0.05)
    check(meta["camera"] == saved["camera"] and same(meta["time"], saved["time"])
          and same(index * 0.05, meta["time"]) and 0 <= index < len(poses)
          and np.array_equal(qpos, poses[index]), "Camera pose or timestamp")
    return meta, saved, rgb, depth


def refit_rim(mask, dep, m, gate):
    # Repeat vision.py's projection and point selection. In all archived views,
    # every rim candidate survived RANSAC. Refit that entire set directly.
    y, x = np.where((mask > 0) & np.isfinite(dep) & (dep > 0))
    z = dep[y, x]
    check(len(z) == gate["mask_points"] and same(np.median(z), gate["depth_median_m"]),
          "Cup mask or median depth")
    rays = np.column_stack(((x - m["cx"]) * z / m["fx"],
                            (m["cy"] - y) * z / m["fy"], -z))
    points = np.asarray(m["world_cam_pos"]) + rays @ np.asarray(m["world_cam_rot"]).T
    clean = points[np.linalg.norm(points - np.median(points, axis=0), axis=1) < 0.12]
    top = np.percentile(clean[:, 2], 98)
    xy = clean[(clean[:, 2] > top - 0.004) & (clean[:, 2] < top + 0.003), :2]
    check(len(xy) == gate["rim_points"] == gate["rim_inliers"] and len(xy) >= 12,
          "Unexpected candidate/inlier count for this snapshot")
    a, b, k = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))],
                              (xy * xy).sum(1), rcond=None)[0]
    radius = np.sqrt(k + a*a + b*b)
    center = np.array([a, b, top])
    check(0.020 < radius < 0.065 and same(radius, gate["rim_radius"])
          and np.allclose(center, gate["xyz"], atol=1e-7, rtol=0)
          and np.all(np.abs(np.linalg.norm(xy - [a, b], axis=1) - radius) < 0.0025),
          "Rim geometry mismatch")
    return center + [radius, 0, -0.010]


def check_cup(item):
    rec = local(DATA, item["path"])
    sensor = local(SENSORS, item["path"])
    poses = trajectory(rec, sensor, cup=True)
    result = load(rec / "result.json")
    views = ("head", "wrist") if item["mode"] == "dual" else ("head",)
    for view in views:
        meta, gate, rgb, dep = camera(rec / view, sensor / view, poses, True)
        check(gate["allowed"] and gate["scene_xml_sha256"] == meta["scene_xml_sha256"],
              "Rejected gate or inconsistent scene identifier")
        target = refit_rim(png(sensor / view / "prediction.png"), dep, meta, gate)
        if view == "head":
            head = gate
            check(np.allclose(target, result["head_target_m"], atol=1e-7, rtol=0),
                  "Initial grasp target")
            blank = rec / view / "blank_gate.json"
            if blank.exists():
                rejected = load(blank)
                check(rejected["blank"] and not rejected["allowed"]
                      and rejected["rgb_sha256"] == hashlib.sha256(np.full_like(rgb, 127).tobytes()).hexdigest(),
                      "Archived blank-input gate")
        else:
            check(gate["prior_rgb_sha256"] == head["rgb_sha256"], "Mismatched wrist prior")
    check(np.allclose(target, result["target_grasp_world_m"], atol=1e-7, rtol=0),
          "Final grasp target")
    return poses[:208].copy(), head, len(views)


def check_fixture(key, locate):
    rec = local(DATA / "commands", key)
    sensor = local(SENSORS / "commands", key)
    poses = trajectory(rec, sensor)
    command = load(rec / "command.json")
    vision = load(rec / "vision.json")
    fridge = command["task"] == "fridge"
    closing = command["action"] == "close"
    prior = None
    for view in ("head", "wrist"):
        meta, saved, rgb, depth = camera(rec / view, sensor / view, poses, False)
        xyz, mask, pixel, _ = locate(rgb, depth, meta, fridge, closing, prior)
        check(np.allclose(xyz, saved["xyz"], rtol=0, atol=1e-7)
              and np.allclose(xyz, vision[view + "_xyz"], rtol=0, atol=1e-7)
              and np.array_equal(pixel, saved["pix"])
              and np.array_equal(mask, png(sensor / view / "inliers.png"))
              and np.count_nonzero(mask) == saved["inliers"], f"{view} measurement")
        for image, grid in ((np.full_like(rgb, 127), depth), (rgb, np.full_like(depth, np.nan))):
            try:
                locate(image, grid, meta, fridge, closing, prior)
            except ValueError:
                continue
            raise ValueError(f"{view}: blank or missing-depth control accepted")
        prior = xyz


def main():
    check_files()
    sys.path.insert(0, str(ROOT / "src" / "vlai_l1"))
    from handle_rgbd import locate

    records = load(DATA / "audit_all.json")
    fixtures = load(DATA / "commands" / "command_audit.json")["trials"]
    check(len(records) == 8 and len(fixtures) == 10, "Unexpected trial count")
    cups = {}
    for item in records:
        cups[item["case"]] = check_cup(item)
        print(f'{item["case"]}: cup geometry and trajectory match.')
    dual = [key for key in cups if "-dual-" in key]
    check(len(cups) == 8 and len(dual) == 4, "Expected four distinct cup pairs")
    for key in dual:
        a, b = cups[key], cups[key.replace("-dual-", "-head-")]
        check(a[1] == b[1] and len(a[0]) == 208 and np.array_equal(a[0], b[0]),
              key + ": initial pairs differ")
    print(f"{sum(c[2] for c in cups.values())} cup views refitted from saved masks. "
          "All four pairs match for 208 poses.")
    for key in fixtures:
        check_fixture(key, locate)
        print(f"{key}: both RGB-D measurements and trajectory match.")
    print("20 fixture views reproduced, 40 blank/missing-depth inputs rejected.")
    print("All 18 records checked. No neural inference or physics replay was run.")


if __name__ == "__main__":
    try:
        import numpy as np
        import cv2
        main()
    except (ImportError, OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        sys.exit(f"Sensor verification failed: {exc}")
