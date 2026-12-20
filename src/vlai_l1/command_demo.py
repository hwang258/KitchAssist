"""Render one or more independent L1 command runs in order.

python -B command_demo.py RUN1 [RUN2 ...] --out command_demo.mp4
Input is a recorded 20 Hz fixture video plus command.json, vision.json,
head/overlay.png, wrist/overlay.png, fixture_frames.json and result.json.
Output is 1080p at 20 fps. Only the recorded motion is accelerated (3x).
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
    DIM, FPS, GREEN, PAPER, RULE, SIZE, WHITE, YELLOW, executable, font,
    panel_label, paste_fit, read, title, write,
)

SPEED = 3
TASK = {"fridge": "冰箱门", "faucet": "水龙头手柄"}
ACTION = {"open": "打开", "close": "关闭", "cycle": "先打开再关闭"}
STAGES = {
    "approach": "右臂接近目标", "inspect": "右腕近距离观察",
    "align": "对准操作位置", "adjust": "腕部复核后调整",
    "pinch": "闭合夹爪", "pull": "沿铰链轨迹拉开门", "hold": "保持当前角度",
    "close": "推回冰箱门", "lift": "抬起手柄", "hold_on": "保持开启",
    "lower": "压回手柄", "settle": "等待机构稳定", "hold_off": "保持关闭",
    "release": "松开夹爪", "withdraw": "右臂撤离", "retreat": "右臂撤离",
    "open": "转到开启位置", "grasp": "抓住把手", "push": "沿圆弧推回",
}


def deg(value, places=2):
    if value is None:
        return "—"
    degrees = round(math.degrees(value), places)
    return f"{degrees or 0:.{places}f}°"


def load(folder):
    cmd = read(folder / "command.json")
    task, action = cmd["task"], cmd["action"]
    if task not in TASK or action not in ACTION or not cmd["text"].strip():
        raise ValueError(f"Unsupported command in {folder}")
    vis = read(folder / "vision.json")
    for key in ("head_xyz", "wrist_xyz"):
        xyz = np.asarray(vis[key], dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid {key} in {folder}")
    if not math.isfinite(vis["correction_mm"]) or vis["correction_mm"] < 0:
        raise ValueError(f"Invalid localization delta in {folder}")
    rows = read(folder / "fixture_frames.json")
    times = np.array([r["time"] for r in rows])
    angles = np.degrees([r["angle"] for r in rows])
    if (len(rows) < 2 or not np.allclose(np.diff(times), 1/FPS, atol=1.e-4)
            or not np.isfinite(angles).all()):
        raise ValueError(f"Expected finite 20 Hz fixture trace in {folder}")
    result = read(folder / "result.json")
    if not isinstance(result["success"], bool) or len(result["contact_samples"]) != 2:
        raise ValueError(f"Invalid result in {folder}")
    for key in ("open_min", "closed_max"):
        if result.get(key) is not None and not math.isfinite(result[key]):
            raise ValueError(f"Invalid {key} in {folder}")
    return dict(
        folder=folder, cmd=cmd, vis=vis, rows=rows, result=result, angles=angles,
        target=TASK[task], description=ACTION[action] + TASK[task],
        scope=("简化双开门冰箱，仅操作一扇门" if task == "fridge"
               else "观察手柄开关，不模拟水流"),
        joint="门铰链角度" if task == "fridge" else "手柄转角",
    )


def quote(d, text):
    """Preserve the recorded wording, fitting a long command on two lines."""
    phrase = "“" + " ".join(text.splitlines()) + "”"
    for size in range(61, 26, -2):
        f = font(size, "bold")
        if f.getlength(phrase) <= 1790:
            write(d, 48, 178, phrase, size, WHITE, "bold")
            return
    for size in range(40, 20, -2):
        f = font(size, "bold")
        split = len(phrase)//2
        parts = [phrase[:split], phrase[split:]]
        if all(f.getlength(s) <= 1790 for s in parts):
            for i, part in enumerate(parts):
                write(d, 48, 147 + i*57, part, size, WHITE, "bold")
            return
    raise ValueError("The command exceeds two full caption lines")


def intro(run, index, total):
    bg = Image.new("RGB", SIZE, PAPER)
    d = title(bg, "中文指令", f"{index:02d} / {total:02d}     {run['description']}")
    quote(d, run["cmd"]["text"])
    vis = run["vis"]
    for n, (key, label) in enumerate((
        ("head", "头部定位    /    Femto Bolt"),
        ("wrist", "右腕复核    /    D405"),
    )):
        x = 48 + 920*n
        write(d, x, 276, label, 35, GREEN, "bold")
        with Image.open(run["folder"] / key / "overlay.png") as im:
            paste_fit(bg, im, x, 320, 904, 509)
        xyz = "     ".join(f"{v:.4f}" for v in vis[key + "_xyz"])
        write(d, x, 875, "XYZ  (m)", 30, DIM, "number")
        write(d, x+888, 875, xyz, 34, WHITE, "number", "rm")
    d.line((48, 925, 1872, 925), fill=RULE, width=2)
    write(d, 48, 984, "两次定位相差", 34, DIM)
    write(d, 295, 980, f"{vis['correction_mm']:.2f} mm", 46, GREEN, "number")
    write(d, 48, 1040, "两次估计的差值不能代表绝对定位精度。", 26, DIM)
    write(d, 1872, 977, "固定工位    /    RGB-D 几何识别    /    已知机构尺寸", 31, WHITE, "bold", "rm")
    write(d, 1872, 1037, "两台虚拟相机分别观测，绿色轮廓和标记来自本次仿真。", 26, DIM, anchor="rm")
    return bg


def graph(angles):
    # Use the entire sampled signal, including frames skipped in the 3x presentation.
    lo, hi = min(float(angles.min()), 0.), max(float(angles.max()), 1.)
    xs = np.linspace(1564, 1872, len(angles))
    ys = 670 - (angles - lo)*167/(hi-lo)
    return list(zip(xs.tolist(), ys.tolist())), 670 + lo*167/(hi-lo)


def motion(run, curve, frame, i):
    row = run["rows"][i]
    stage = STAGES.get(row["phase"], "右臂运动")
    if run["cmd"]["task"] == "faucet" and row["phase"] == "close":
        stage = "压回手柄"
    bg = Image.new("RGB", SIZE, PAPER)
    d = title(bg, "动作回放", run["target"] + "    /    " + stage)
    for k, label in enumerate(("L1 固定工位", "右手夹爪", "虚拟头部相机   Femto Bolt", "虚拟腕部相机   D405")):
        col, line = k % 2, k // 2
        x, y = 48+746*col, 139+426*line
        panel = frame.crop((800*col, 450*line, 800*(col+1), 450*(line+1)))
        bg.paste(panel.resize((730, 411), Image.Resampling.BILINEAR), (x, y))
        panel_label(bg, x, y+361, label, line == 1)
    x, end = 1564, 1872
    write(d, x, 167, "仿真时间", 30, DIM)
    write(d, end, 167, f"{SPEED}× 回放", 29, GREEN, "bold", "rm")
    write(d, x, 238, f"{row['time']:.2f} s", 50, WHITE, "number")
    d.line((x, 306, end, 306), fill=RULE, width=2)
    write(d, x, 356, run["joint"], 30, DIM)
    write(d, x, 423, deg(row["angle"], 1), 55, GREEN, "number")
    points, zero = curve
    d.line((x, zero, end, zero), fill=RULE, width=2)
    if i:
        d.line(points[:i+1], fill=GREEN, width=4)
    px, py = points[i]
    d.ellipse((px-5, py-5, px+5, py+5), fill=GREEN)
    write(d, x, 715, "起始角度", 27, DIM)
    write(d, end, 715, deg(run["rows"][0]["angle"], 1), 31, WHITE, "number", "rm")
    d.line((x, 765, end, 765), fill=RULE, width=2)
    write(d, x, 825, "右臂接触控制", 32, WHITE, "bold")
    write(d, x, 889, "双相机定位", 29, DIM)
    write(d, x, 948, "已知机构尺寸", 29, DIM)
    write(d, 48, 1033, run["scope"], 28, DIM)
    write(d, 1872, 1033, "MuJoCo    /    仿真关节角度", 28, DIM, anchor="rm")
    return bg


def summary(run, first, last):
    result = run["result"]
    action = run["cmd"]["action"]
    passed = result["success"]
    color = GREEN if passed else YELLOW
    bg = Image.new("RGB", SIZE, PAPER)
    d = title(bg, "单次判定", run["description"])
    write(d, 48, 161, "任务通过" if passed else "任务未通过", 39, color, "bold")
    write(d, 1872, 161, "右臂接触控制    /    " + run["scope"], 30, DIM, anchor="rm")
    for n, (im, label) in enumerate(((first, "开始"), (last, "结束"))):
        x = 48+920*n
        bg.paste(im.resize((904, 509), Image.Resampling.LANCZOS), (x, 220))
        angle = run["rows"][0 if n == 0 else -1]["angle"]
        panel_label(bg, x, 679, label + "    " + deg(angle), False)
    for i, (which, caption, field) in enumerate((
        ("open", "保持打开时最小角度", "open_min"),
        ("close", "关闭检查时最大角度", "closed_max"),
    )):
        x = 48 + 920*i
        if action not in (which, "cycle"):
            write(d, x, 820, ("开启" if i == 0 else "关闭") + "不在本次指令内", 35, DIM)
            continue
        write(d, x, 809, caption, 32, DIM)
        write(d, x+878, 809, deg(result.get(field)), 53, color, "number", "rm")
        write(d, x, 899, ("开启" if i == 0 else "关闭") + "阶段的接触采样数", 30, DIM)
        count = result["contact_samples"][i]
        write(d, x+878, 899, "—" if count is None else str(count), 42, WHITE, "number", "rm")
    d.line((48, 955, 1872, 955), fill=RULE, width=2)
    write(d, 48, 1015, "每个工位独立运行，结果仅对应本次仿真。", 30, DIM)
    write(d, 1872, 1015, "固定工位    /    已知机构尺寸    /    RGB-D 几何识别", 30, DIM, anchor="rm")
    return bg


def segment(run, index, total, emit):
    path = run["folder"] / "fixture_raw.mp4"
    cap = cv2.VideoCapture(str(path))
    rows = run["rows"]
    curve = graph(run["angles"])
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > .01:
            raise ValueError(f"Expected a {FPS} fps video at {path}")
        emit(intro(run, index, total), 5*FPS)
        for i in range(len(rows)):
            ok, bgr = cap.read()
            if not ok or bgr.shape != (900, 1600, 3):
                raise ValueError(f"Missing or malformed frame {i} in {path}")
            if i % SPEED and i != len(rows)-1:
                continue
            frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if i == 0:
                first = frame.crop((800, 0, 1600, 450))
            if i % SPEED == 0:
                emit(motion(run, curve, frame, i))
        if cap.read()[0]:
            raise ValueError(f"Extra frames in {path}")
        emit(summary(run, first, frame.crop((800, 0, 1600, 450))), 4*FPS)
    finally:
        cap.release()


def compose(folders, output, ffmpeg):
    if output.suffix.lower() != ".mp4" or any(
            output.resolve() == (p / "fixture_raw.mp4").resolve() for p in folders):
        raise ValueError("Choose a separate .mp4 path for the compilation")
    runs = [load(p) for p in folders]
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem+".partial.mp4")
    cmd = [str(ffmpeg), "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def emit(image, repeat=1):
            nonlocal count
            data = image.tobytes()
            for _ in range(repeat):
                proc.stdin.write(data)
            count += repeat
        try:
            for index, run in enumerate(runs, 1):
                print(f"{index}/{len(runs)}  {run['folder']}  {count/FPS:.2f}s", flush=True)
                segment(run, index, len(runs), emit)
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError(f"FFmpeg exited {proc.returncode}")
    tmp.replace(output)
    print(f"{output} | {count} frames | {count/FPS:.2f} s | 1920x1080 @ {FPS} fps")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ffmpeg", default=executable())
    args = cli.parse_args()
    if not args.ffmpeg:
        cli.error("Supply --ffmpeg PATH or install imageio-ffmpeg")
    compose(args.runs, args.out, args.ffmpeg)
