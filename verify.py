"""Check the archived L1 milestone trials offline. Run: python verify.py

Python 3.10+ standard library only. Reads the supplied files without changing them.
The traces contain sampled poses, angles and contacts. Peak joint speeds, support
surface names and unexpected contacts come from the simulator's result summaries.
No camera inference, dynamics simulation or hardware execution is performed.
Exit 0 means the records agree, including the documented limit violations.
"""

import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
LIMIT = 0.20


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(x, y):
    return math.isclose(x, y, abs_tol=1e-7, rel_tol=1e-9)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def local(base, name):
    path = (base / name).resolve()
    check(path.is_relative_to(base.resolve()), "Path outside package")
    return path


def check_manifest():
    manifest = ROOT / "SHA256SUMS"
    if not manifest.is_file():
        print("No SHA256SUMS present. Checking the recorded trace hashes only.")
        return
    entries = set()
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        path = local(ROOT, name)
        check(path not in entries, "Duplicate manifest entry: " + name)
        entries.add(path)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        check(h.hexdigest() == expected.lower(), "Checksum mismatch: " + name)
    check(entries, "Empty SHA256SUMS")
    print(f"SHA256SUMS: {len(entries)} files match.")


def check_sources(cups, trials):
    index = load(DATA / "sources.json")
    paths = {r["case"]: local(DATA, r["path"]) for r in cups}
    paths.update({k: local(DATA / "commands", k) for k in trials})
    check(paths.keys() == index.keys(), "Source index mismatch")
    count = 0
    for key, folder in paths.items():
        recorded = load(folder / "config.json")["source"]
        found = {}
        for filename in index[key]:
            src = local(ROOT, filename)
            module = "command.py" if src.name == "command_v1.py" else src.name
            found[module] = hashlib.sha256(src.read_bytes()).hexdigest()
            count += 1
        check(found == recorded, key + ": original source hashes differ")
    print(f"Source files match all {count} run-time hash entries.")


def trace(folder, expected, dt):
    raw = (folder / "trace.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected["trace_sha256"],
          f"{folder.name}: trace SHA-256 mismatch")
    rows = json.loads(raw)
    check(len(rows) >= 5 and all(same(b["time"] - a["time"], dt)
          for a, b in zip(rows, rows[1:])), f"{folder.name}: invalid sampling")
    return rows


def cup(record, ref):
    key = record["case"]
    folder = local(DATA, record["path"])
    cfg = load(folder / "config.json")
    result = load(folder / "result.json")
    rows = trace(folder, ref, 0.05)
    check(record["path"] == ref["path"] and len(rows) == record["frames"]
          and cfg["layout"] == 6 and cfg["scene_seed"] == 42
          and cfg["style"] == record["style"] and cfg["mode"] == record["mode"]
          and cfg["head_x_bias_mm"] == record["bias_mm"], key + ": configuration")
    start = result["cup_start"]
    phase_mm = {}
    close = []
    for row in rows:
        check(same(row["cup"][2] - start[2], row["lift_m"]), key + ": lift")
        dist = 1000 * math.dist(row["cup"][:2], start[:2])
        phase_mm[row["phase"]] = dist
        if row["phase"] == "close":
            close.append(dist)
    check(phase_mm.keys() == ref["phase_mm"].keys()
          and all(same(v, ref["phase_mm"][k]) for k, v in phase_mm.items())
          and same(max(close), ref["close_peak_mm"])
          and same(max(close), record["peak_close_xy_mm"])
          and same(dist, record["final_xy_mm"]) and same(dist, ref["end_mm"]),
          key + ": horizontal displacement")
    hold = [row for row in rows if row["phase"] == "hold"]
    check(len(hold) == 20 and same(hold[-1]["time"] - hold[0]["time"], 0.95),
          key + ": missing consecutive hold samples")
    lift = min(row["lift_m"] for row in hold)
    check(same(lift * 1000, ref["min_lift_mm"]), key + ": minimum hold lift")
    success = (lift > 0.04
               and all(len(r["finger_cup_contact_N"]) == 2
                       and min(r["finger_cup_contact_N"]) > 0.02 for r in hold)
               and all(0 <= r["base_delta_m"] < 0.001 for r in rows)
               and abs(rows[-1]["lift_m"]) < 0.008
               and rows[-1]["finger_cup_contact_N"] == [0, 0]
               and any(n.startswith("island_island_group_top_") or "counter" in n
                       for n in result["support"]))
    peak = max(result["max_qvel"][9:15])  # Right arm joints 1-6
    check(success == record["success"] == result["success"]
          and same(peak, ref["speed"]) and same(peak, record["max_right_j1_j6_rad_s"]),
          key + ": task or speed mismatch")
    print(f"{key:14} final XY {dist:6.2f} mm   hold min {lift*1000:6.2f} mm   "
          f"peak {peak:.5f} rad/s" + ("   OVER LIMIT" if peak > LIMIT else ""))
    return success, peak <= LIMIT


def fixture(key, record, ref, parse):
    folder = local(DATA / "commands", key)
    cfg = load(folder / "config.json")
    cmd = load(folder / "command.json")
    result = load(folder / "result.json")
    vision = load(folder / "vision.json")
    door = cmd["task"] == "fridge"
    action = cmd["action"]
    check(cfg["layout"] == 6 and cfg["seed"] == 42 and cfg["style"] == 9
          and parse(cmd["text"]) == cmd == cfg["task"] == record["command"],
          key + ": configuration or intent")
    rows = trace(folder, ref, 0.05 if door else 0.01)
    modes = ("pull", "close") if door else ("lift", "lower")
    counts = [sum(row["finger_hits"] >= (2 if door else 1)
                  for row in rows if row["phase"] == mode) for mode in modes]
    released = all(row["finger_hits"] == 0 for row in rows[-5:])
    check(all(r["finger_hits"] == sum(r["contact"]) for r in rows)
          and counts == result["contact_samples"] == record["contacts"]
          and released == result["released"], key + ": contacts")
    high = None if action == "close" else min(
        r["angle"] for r in rows if r["phase"] in ("hold", "hold_on")
        or (action == "open" and r["phase"] == "withdraw"))
    low = None if action == "open" else max(
        abs(r["angle"]) for r in rows if r["phase"] in ("hold_off", "withdraw"))
    check(high == result["open_min"] == ref["open"] == record["open_min_rad"]
          and low == result["closed_max"] == ref["closed"] == record["closed_abs_max_rad"],
          key + ": angle summary")
    success = (released and not result["other_contacts"]
               and (action == "close" or (high > (0.70 if door else 0.40) and counts[0] > 0))
               and (action == "open" or (low < 0.10 and counts[1] > 0)))
    speeds = result["max_velocity"]
    peak = max(speeds[:6] + speeds[9:15])  # Both arms, joints 1-6
    target = vision["wrist_xyz"]
    error = 1000 * math.dist(target, result["posthoc_reference"])
    check(target == record["target"] and same(error, ref["err"])
          and same(error, record["wrist_error_mm"]), key + ": wrist error")
    check(success == record["task_pass"] == result["success"]
          and same(peak, ref["speed"]) and same(peak, record["j1_j6_peak_rad_s"])
          and (peak <= LIMIT) == record["speed_pass"], key + ": task or speed mismatch")
    angles = ["   -  " if a is None else f"{a:6.4f}" for a in (high, low)]
    print(f"{key:14} open {angles[0]} rad    closed {angles[1]} rad   "
          f"peak {peak:.5f} rad/s" + ("   OVER LIMIT" if peak > LIMIT else ""))
    return success, peak <= LIMIT, target, cfg["shift_mm"]


def main():
    check_manifest()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src" / "vlai_l1"))
    from intent import parse

    ref = load(DATA / "checked_metrics.json")
    cups = load(DATA / "audit_all.json")
    ledger = load(DATA / "commands" / "command_audit.json")
    trials = ledger["trials"]
    check(len(cups) == len(ref["cups"]) == 8
          and {r["case"] for r in cups} == set(ref["cups"])
          and len(trials) == 10 and trials.keys() == ref["fixtures"].keys()
          and len(ledger["translations"]) == 2
          and ledger["translations"] == ref["translation"], "Trial index mismatch")
    check_sources(cups, trials)
    print("Archived observations. Speed limit 0.20 rad/s on joints 1-6.")
    a = {r["case"]: cup(r, ref["cups"][r["case"]]) for r in cups}
    b = {k: fixture(k, v, ref["fixtures"][k], parse) for k, v in trials.items()}
    for key, item in ledger["translations"].items():
        baseline = b[key.replace("shift", "")][2]
        delta = [(x - y) * 1000 for x, y in zip(b[key][2], baseline)]
        shift = b[key][3]
        applied = [0, shift, 0] if trials[key]["command"]["task"] == "fridge" else [shift, 0, 0]
        residual = math.dist(delta, applied)
        check(applied == item["applied_mm"] and same(residual, item["residual_mm"])
              and (residual < 1) == item["within_1mm_3d"], key + ": translation")
        print(f"{key:14} 3D translation residual {residual:.3f} mm"
              + ("   OUTSIDE 1 mm TOLERANCE" if residual >= 1 else ""))
    for kind, trials, over in (("Cup", a, {"9-head-30"}),
                               ("Fixture", b, {"vc_faopen1", "vc_faclose1"})):
        passed = sum(v[0] for v in trials.values())
        misses = {k for k, v in trials.items() if not v[1]}
        n = len(trials)
        print(f"{kind}: task {passed}/{n}, speed {n-len(misses)}/{n}.")
        check(passed == n and misses == over, kind + ": unexpected outcomes")
    print("Verified 18 recorded trials. No simulation or model inference was run.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, ImportError) as exc:
        sys.exit(f"Verification failed: {exc}")
