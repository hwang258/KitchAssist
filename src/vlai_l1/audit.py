"""Recompute grasp criteria and check evidence integrity, without a simulator.

Usage: python audit.py RUN_DIR
Exit 0 means consistent evidence. Check "success" separately for task outcome.
No model inference or physics replay is performed here.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def numbers(values, shape, name):
    x = np.asarray(values, dtype=float)
    require(x.shape == shape and np.isfinite(x).all(), f"Invalid {name}")
    return x


def camera(folder, xml_hash, nq):
    gate = read(folder / "gate.json")
    name = folder.name
    with Image.open(folder / "input.png") as im:
        rgb = np.asarray(im.convert("RGB"))
    depth = np.load(folder / "depth.npy", allow_pickle=False)
    qpos = np.load(folder / "qpos.npy", allow_pickle=False)
    require(depth.shape == rgb.shape[:2] and depth.dtype == np.dtype("<f4"),
            f"{name} depth grid must be aligned float32")
    require(np.any(np.isfinite(depth) & (depth > 0)), f"{name} has no valid depth")
    numbers(qpos, (nq,), name + " qpos")
    for key, actual in {
        "scene_xml_sha256": xml_hash,
        "rgb_sha256": digest(rgb.tobytes()),
        "depth_sha256": digest(depth.tobytes()),
        "snapshot_qpos_sha256": digest(qpos.astype("<f8").tobytes()),
    }.items():
        require(gate[key] == actual, f"{name} {key} mismatch")
    require(gate["allowed"] is True and gate["camera"], f"{name} gate not accepted")
    center = numbers(gate["xyz"], (3,), name + " center")
    radius = float(gate["rim_radius"])
    require(np.isfinite(radius) and radius > 0, f"Invalid {name} radius")
    return gate, center + [radius, 0.0, -0.010]


def audit(folder):
    result = read(folder / "result.json")
    trace = read(folder / "trace.json")
    n = len(trace)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
        qpos = archive["qpos"]
    require(n > 0 and qpos.ndim == 2 and qpos.shape[0] == n and qpos.shape[1] > 0
            and np.isfinite(qpos).all(), "Invalid trajectory or frame count")
    mode = result["mode"]
    require(mode in ("dual", "head"), "Unknown mode")
    xml_hash = digest((folder / "scene.xml").read_bytes())
    head, target = camera(folder / "head", xml_hash, qpos.shape[1])
    correction = None
    if mode == "dual":
        wrist, refined = camera(folder / "wrist", xml_hash, qpos.shape[1])
        for key in ("camera", "rgb_sha256", "depth_sha256", "snapshot_qpos_sha256"):
            require(head[key] != wrist[key], f"Identical head and wrist {key}")
        correction = float(np.linalg.norm(refined - target) * 1000)
        target = refined
    actual = numbers(result["target_grasp_world_m"], (3,), "grasp target")
    require(np.allclose(actual, target, rtol=0, atol=1e-7), "Target differs from selected rim")

    def series(key, *shape):
        return numbers([r[key] for r in trace], (n, *shape), key)

    times = series("time")
    require(np.all(np.diff(series("step")) > 0) and np.all(np.diff(times) > 0),
            "Steps and time must increase")
    hold = np.flatnonzero([r["phase"] == "hold" for r in trace])
    require(hold.size == result["hold_frames"] == 20 and np.all(np.diff(hold) == 1)
            and np.allclose(np.diff(times[hold]), 0.05, rtol=0, atol=1e-6),
            "Expected 20 consecutive hold samples at 20 Hz")
    start = numbers(result["cup_start"], (3,), "cup_start")
    lift = series("cup", 3)[:, 2] - start[2]
    require(np.allclose(lift, series("lift_m"), rtol=0, atol=1e-7), "Lift differs from cup z")
    force = series("finger_cup_contact_N", 2)
    base = series("base_delta_m")
    require(np.all(force >= 0) and np.all(base >= 0), "Negative normal force or base distance")
    minimum = float(lift[hold].min())
    require(abs(minimum - result["min_hold_lift_m"]) < 1e-7, "Minimum lift mismatch")
    checks = {
        "height": minimum > .04,
        "contact": bool(np.all(force[hold] > .02)),
        "fixed_base": bool(base.max() < .001),
        "released_at_start_height": bool(abs(lift[-1]) < .008 and np.all(force[-1] == 0)),
    }
    checks['island_support'] = any(n.startswith('island_island_group_top_') or 'counter' in n for n in result['support'])
    success = all(checks.values())
    require(result["success"] is success, f"Success mismatch for {checks}")
    return dict(consistent=True, mode=mode, success=success, checks=checks, frames=n,
                hold_frames=int(hold.size), min_hold_lift_m=minimum,
                min_hold_finger_normal_N=force[hold].min(axis=0).tolist(),
                max_base_delta_m=float(base.max()), final_lift_m=float(lift[-1]),
                grasp_correction_mm=correction)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Usage: python audit.py RUN_DIR")
        print(json.dumps(audit(Path(sys.argv[1])), allow_nan=False))
    except Exception as error:
        print(json.dumps(dict(consistent=False, error=f"{type(error).__name__}: {error}")))
        sys.exit(1)
