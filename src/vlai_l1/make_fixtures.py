"""Compose L1 fridge or faucet contact footage with the recorded joint angle.

python -B make_fixtures.py fridge|faucet RUN OUTPUT.mp4
RUN contains fixture_raw.mp4 (1600x900, 20 fps, four equal quadrants),
fixture_frames.json (time, angle in radians, phase) and result.json.
Motion is shown at double speed. The chart uses every recorded angle.
Results use the original experiment's sampling and phase conventions.
"""
import argparse
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.dont_write_bytecode = True
from make_demo import (
    DIM, FPS, GREEN, PAPER, RULE, SIZE, WHITE, YELLOW, executable,
    panel_label, paste_fit, read, title, write,
)

PHASES = {
    "approach": "右臂接近把手", "align": "夹爪对准把手", "pinch": "闭合夹爪",
    "pull": "沿铰链轨迹拉开门", "hold": "保持冰箱门打开", "close": "推回冰箱门",
    "lift": "抬起水龙头手柄", "hold_on": "保持手柄打开", "lower": "压回手柄",
    "settle": "等待手柄稳定", "hold_off": "保持手柄关闭",
    "release": "松开夹爪", "withdraw": "右臂撤离",
}


def degrees(rad, digits=2):
    value = round(math.degrees(rad), digits)
    return f"{value or 0.:.{digits}f}°"


def parameters(task, result):
    """Mirror fridge_full.py and faucet_l1.py. Contact statistics differ."""
    fridge = task == "fridge"
    if fridge:
        if result.get("robot") != "VLAI L1":
            raise ValueError("Expected an L1 fridge result")
        high, low = result["min_hold_rad"], result["max_withdraw_angle"]
        counts = [result["bilateral_pull_samples"], result["bilateral_close_samples"]]
        threshold = .7
    else:
        if result.get("reduced_fixture") or "L1" not in result["method"]:
            raise ValueError("Expected a full-kitchen L1 faucet result")
        high, low = result["open_min"], result["closed_abs_max"]
        counts = result["contact_samples"]
        threshold = .4
    if len(counts) != 2 or not np.isfinite([high, low, *counts]).all():
        raise ValueError("Incomplete angle or contact measurements")
    opened, closed = high > threshold and counts[0] > 0, low < .1 and counts[1] > 0
    if (opened and closed) != result["success"]:
        raise ValueError("Reported success contradicts the recorded thresholds")
    return dict(
        fridge=fridge, high=high, low=low, threshold=threshold, counts=counts,
        opened=opened, closed=closed, hold="hold" if fridge else "hold_on",
        name="冰箱门" if fridge else "水龙头",
        joint="门铰链角度" if fridge else "手柄转角",
        note="双开门冰箱简化模型，仅操作一扇门" if fridge else "仅模拟水龙头手柄开关，不模拟水流",
    )


def intro(spec, external):
    canvas = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(canvas)
    write(d, 55, 73, "ROBOCASA   /   MUJOCO", 32, GREEN, "label")
    write(d, 1865, 73, "U 型厨房    ·    固定工位    ·    右臂接触控制", 31, DIM, anchor="rm")
    d.line((56, 135, 1864, 135), fill=RULE, width=2)
    paste_fit(canvas, external, 692, 201, 1172, 660)
    write(d, 56, 245, "VLAI L1    /    XArm V10", 38, GREEN, "bold")
    write(d, 50, 385, "开关" + spec["name"], 96, WHITE, "bold")
    write(d, 56, 551, "已知把手位置和转轴", 41)
    write(d, 56, 625, "右臂沿圆弧运动", 41)
    write(d, 56, 699, "夹爪接触带动" + ("门扇" if spec["fridge"] else "手柄"), 41)
    write(d, 56, 830, "逆运动学规划    /    PD 力矩控制", 32, DIM)
    d.line((56, 935, 1864, 935), fill=RULE, width=2)
    write(d, 56, 1004, spec["note"], 30)
    write(d, 1864, 1004, "仿真回放    /    两台虚拟相机仅用于观察", 30, DIM, anchor="rm")
    return canvas


def chart(rows, spec):
    angles = np.degrees([r["angle"] for r in rows])
    lo = min(-2., np.min(angles)-1.)
    hi = max(np.max(angles), math.degrees(spec["threshold"])) * 1.12
    x = np.linspace(1564, 1872, len(angles))

    def y(angle):
        return 660 - 175*(angle-lo)/(hi-lo)

    return list(zip(x.tolist(), y(angles).tolist())), y(0.), y(math.degrees(spec["threshold"]))


def action(spec, rows, i, graph, frame):
    row = rows[i]
    canvas = Image.new("RGB", SIZE, PAPER)
    d = title(canvas, spec["name"], PHASES[row["phase"]])
    labels = ["L1 固定工位", "右手夹爪", "虚拟头部相机   Femto Bolt", "虚拟腕部相机   D405"]
    for k, label in enumerate(labels):
        col, line = k % 2, k // 2
        x, y = 48+746*col, 139+426*line
        panel = frame.crop((800*col, 450*line, 800*(col+1), 450*(line+1)))
        canvas.paste(panel.resize((730, 411), Image.Resampling.BILINEAR), (x, y))
        panel_label(canvas, x, y+361, label, line == 1)

    x, end = 1564, 1872
    write(d, x, 170, "仿真时间", 30, DIM)
    write(d, end, 170, "2× 回放", 29, GREEN, "bold", "rm")
    write(d, x, 237, f"{row['time']:.2f} s", 50, WHITE, "number")
    d.line((x, 306, end, 306), fill=RULE, width=2)
    write(d, x, 361, spec["joint"], 30, DIM)
    write(d, x, 425, degrees(row["angle"], 1), 55, GREEN, "number")
    points, zero, threshold = graph
    d.line((x, zero, end, zero), fill=RULE, width=2)
    for px in range(x, end-6, 15):
        d.line((px, threshold, px+6, threshold), fill=YELLOW, width=2)
    if i:
        d.line(points[:i+1], fill=GREEN, width=4)
    px, py = points[i]
    d.ellipse((px-5, py-5, px+5, py+5), fill=GREEN)
    write(d, x, 707, f"开启阈值   {degrees(spec['threshold'], 1)}", 27, YELLOW)
    d.line((x, 762, end, 762), fill=RULE, width=2)
    write(d, x, 824, "右臂接触控制", 31, WHITE, "bold")
    write(d, x, 891, "已知把手位置", 29, DIM)
    write(d, x, 947, "相机仅用于观察", 29, DIM)
    write(d, 48, 1033, spec["note"], 28, DIM)
    write(d, 1872, 1033, "MuJoCo    /    仿真关节角度", 28, DIM, anchor="rm")
    return canvas


def conclusion(spec, held, last):
    canvas = Image.new("RGB", SIZE, PAPER)
    name = spec["name"] if spec["fridge"] else "水龙头手柄"
    passed = spec["opened"] and spec["closed"]
    d = title(canvas, "单次结果", ("右臂打开并关闭" + name) if passed else name + "未通过全部开关判据")
    kind = "双指同时接触" if spec["fridge"] else "至少一指接触"
    freq = "20 Hz 采样" if spec["fridge"] else "按 10 ms 窗口统计"
    low_label = "撤离时最大门角" if spec["fridge"] else "关停和撤离时的最大绝对转角"
    for n, (im, label, value, ok, rule) in enumerate([
        (held, "保持打开时的最小角度", spec["high"], spec["opened"], f"> {degrees(spec['threshold'])}"),
        (last, low_label, spec["low"], spec["closed"], f"< {degrees(.1)}"),
    ]):
        x = 48 + 920*n
        color = GREEN if ok else YELLOW
        canvas.paste(im.resize((904, 509), Image.Resampling.LANCZOS), (x, 135))
        panel_label(canvas, x, 594, "开启保持阶段" if not n else "撤离末帧", False)
        write(d, x, 712, label, 31, DIM)
        write(d, x+895, 712, ("开启" if not n else "关闭") + ("通过" if ok else "未通过"), 33, color, "bold", "rm")
        write(d, x, 795, degrees(value), 64, color, "number")
        write(d, x+895, 795, "判据   " + rule, 30, DIM, anchor="rm")
        count = spec["counts"][n]
        write(d, x, 886, ("开启" if not n else "关闭") + "阶段    /    " + kind, 30, DIM)
        write(d, x+895, 886, f"{count} " + ("个采样点" if spec["fridge"] else "个时间窗"), 31, WHITE, "bold", "rm")
    d.line((48, 942, 1872, 942), fill=RULE, width=2)
    write(d, 48, 1007, f"开和关各需记录到接触，{freq}。", 29, DIM)
    write(d, 1872, 1007, spec["note"], 29, DIM, anchor="rm")
    return canvas


def compose(task, folder, output, ffmpeg):
    source = folder / "fixture_raw.mp4"
    if output.resolve() == source.resolve() or output.suffix.lower() != ".mp4":
        raise ValueError("Choose a new .mp4 output, different from fixture_raw.mp4")
    rows = read(folder / "fixture_frames.json")
    spec = parameters(task, read(folder / "result.json"))
    times = np.array([r["time"] for r in rows])
    if len(rows) < 2 or not np.allclose(np.diff(times), 1/FPS, atol=1.e-4):
        raise ValueError("Expected a 20 Hz fixture trace")
    if not np.isfinite([r["angle"] for r in rows]).all():
        raise ValueError("Non-finite angular measurement")
    phases = {r["phase"] for r in rows}
    if not phases <= PHASES.keys() or not {spec["hold"], "withdraw"} <= phases:
        raise ValueError(f"Unexpected phases for {task}: {sorted(phases)}")
    hold = [i for i, r in enumerate(rows) if r["phase"] == spec["hold"]]
    middle = hold[len(hold)//2]
    graph = chart(rows, spec)
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_name(output.stem + ".partial.mp4")
    cmd = [str(ffmpeg), "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    cap = cv2.VideoCapture(str(source))
    count = 0
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .01:
            raise ValueError(f"Expected {FPS} fps at {source}")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            def emit(image, repeats=1):
                nonlocal count
                data = image.tobytes()
                for _ in range(repeats):
                    proc.stdin.write(data)
                count += repeats

            try:
                for i in range(len(rows)):
                    ok, bgr = cap.read()
                    if not ok or bgr.shape != (900, 1600, 3):
                        raise ValueError(f"Missing or malformed frame {i}")
                    if i % 2 and i not in (middle, len(rows)-1):
                        continue
                    frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if i == 0:
                        emit(intro(spec, frame.crop((0, 0, 800, 450))), round(3.5 * FPS))
                    if i == middle:
                        held = frame.crop((800, 0, 1600, 450))
                    if i % 2 == 0:
                        emit(action(spec, rows, i, graph, frame))
                if cap.read()[0]:
                    raise ValueError("Extra frames in fixture_raw.mp4")
                emit(conclusion(spec, held, frame.crop((800, 0, 1600, 450))), 5*FPS)
            finally:
                proc.stdin.close()
        if proc.returncode:
            raise RuntimeError(f"FFmpeg exited {proc.returncode}")
        tmp.replace(output)
        print(f"{output} | {count} frames | {count/FPS:.2f} s | 1920x1080 @ {FPS} fps")
    finally:
        cap.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["fridge", "faucet"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--ffmpeg", default=executable())
    args = cli.parse_args()
    if not args.ffmpeg:
        cli.error("Supply --ffmpeg PATH or install imageio-ffmpeg")
    compose(args.task, args.folder, args.output, args.ffmpeg)
