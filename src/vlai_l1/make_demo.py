"""Make a Chinese demonstration of simulated VLAI L1 dual-camera grasping.

Run "python make_demo.py RUN_DIR OUT.mp4" on Windows with Pillow, OpenCV,
NumPy and FFmpeg (ffmpeg on PATH, imageio-ffmpeg, or --ffmpeg PATH).
The original 2x2 replay must be ordered bench/close-up, head/wrist.
Optional hero.png and overview.png show the simulated robot and its kitchen.
All recorded replay frames are used once per motion sequence at 20 fps.
For a separate matched comparison use --compare-head HEAD_DIR --compare-only.
Both runs must have the same camera perturbation, scene and sampling times.
The head-only control can use a 960x540 single close-up replay.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


SIZE = (1920, 1080)
FPS = 20
PAPER, WHITE, DIM, RULE = "#0b171c", "#f4f6ef", "#b1c4c8", "#34484f"
GREEN, YELLOW = "#67ebc2", "#ffca78"
PHASES = {
    "approach": "右臂接近杯子", "inspect": "右腕停在杯口上方",
    "align": "根据腕部测量调整抓取点", "descend": "夹爪向杯沿下降",
    "close": "闭合夹爪", "lift": "右臂向上提起", "hold": "右臂保持高度",
    "lower": "夹爪下降至台面", "release": "松开夹爪", "retreat": "收回右臂",
    "settle": "等待机械臂稳定", "home": "右臂回位", "pregrasp": "右臂接近抓取位置",
}


def executable():
    if path := shutil.which("ffmpeg"):
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        binaries = Path(tempfile.gettempdir()) / "fyp-4090-demo-tools/imageio_ffmpeg/binaries"
        return next(binaries.glob("ffmpeg-win*.exe"), None)


@lru_cache(None)
def font(size, weight):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    name = {"regular": "msyh.ttc", "bold": "msyhbd.ttc", "number": "segoeuib.ttf",
            "label": "segoeuib.ttf"}[weight]
    return ImageFont.truetype(str(fonts / name), size)


def write(d, x, y, s, size, color=WHITE, weight="regular", anchor="lm"):
    d.text((x, y), s, fill=color, font=font(size, weight), anchor=anchor)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_robot(folder):
    """Prevent earlier baseline runs being relabelled as the vendor's L1."""
    path = folder / "scene.xml"
    xml = path.read_bytes()
    tree = ET.fromstring(xml)
    required = {f"l1_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)}
    joints = {j.get("name") for j in tree.findall(".//worldbody//joint")}
    if not required.issubset(joints):
        raise ValueError(f"Expected both L1 arms in {path}")
    sha = hashlib.sha256(xml).hexdigest()
    for channel in ("head", "wrist"):
        gate = folder / channel / "gate.json"
        if gate.is_file() and read(gate).get("scene_xml_sha256", sha) != sha:
            raise ValueError(f"Capture does not match {path}: {gate}")


def paste_fit(bg, im, x, y, w, h):
    fitted = ImageOps.contain(im.convert("RGB"), (w, h), Image.Resampling.LANCZOS)
    bg.paste(fitted, (x + (w-fitted.width)//2, y + (h-fitted.height)//2))


def title(canvas, kind, phrase):
    d = ImageDraw.Draw(canvas)
    write(d, 48, 56, kind, 32, GREEN, "bold")
    d.line((213, 39, 213, 74), fill=RULE, width=3)
    write(d, 249, 54, phrase, 43, WHITE, "bold")
    write(d, 1872, 58, "RoboCasa   /   U 型厨房    ·    VLAI L1 仿真", 29, DIM, anchor="rm")
    return d


def bias_note(bias):
    return (f"人为将头部相机外参沿 X 轴偏移 {bias:+g} mm"
            if bias else "头部相机外参未加偏移")


def cover(hero, overview, bias):
    bg = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(bg)
    write(d, 55, 73, "ROBOCASA   /   MUJOCO", 32, GREEN, "label")
    write(d, 1865, 73, "U 型厨房    ·    固定工位    ·    双相机仿真", 31, DIM, anchor="rm")
    d.line((56, 135, 1864, 135), fill=RULE, width=2)
    paste_fit(bg, hero, 613, 182, 1251, 704)
    write(d, 56, 229, "VLAI L1    /    XArm V10", 39, GREEN, "bold")
    write(d, 50, 358, "右臂抓杯", 101, WHITE, "bold")
    write(d, 56, 482, "头部相机定位杯子", 39)
    write(d, 56, 545, "腕部相机复核抓取点", 39)
    if overview is not None:
        paste_fit(bg, overview, 56, 634, 448, 252)
    d.line((56, 934, 1864, 934), fill=RULE, width=2)
    write(d, 56, 1003, "虚拟 RGB-D 相机    /    头部 Femto Bolt    +    右腕 D405", 30, WHITE)
    if bias:
        write(d, 1864, 1003, bias_note(bias), 30, YELLOW, anchor="rm")
    else:
        write(d, 1864, 1003, "厂商整机 URDF    /    相机安装位姿待实测", 30, DIM, anchor="rm")
    return bg


def perception(folder, result, bias, comparing=False):
    """Show the saved prediction, with a detail crop based only on its extent."""
    gate = read(folder / "gate.json")
    wrist = folder.name == "wrist"
    image = Image.open(folder / "input.png").convert("RGB")
    mask = np.array(Image.open(folder / "prediction.png").convert("L")) > 0
    if mask.shape != (image.height, image.width) or not mask.any() or not gate.get("allowed", True):
        raise ValueError(f"Missing or invalid mask in {folder}")
    yy, xx = np.where(mask)
    crop_h = max(1.8 * np.ptp(yy), 1.4 * np.ptp(xx), image.height * .18)
    scale = min(image.width / 526, image.height / 346, crop_h / 346)
    w, h = round(526 * scale), round(346 * scale)
    x = min(max(0, (int(xx.max()) + int(xx.min()) - w)//2), image.width-w)
    y = min(max(0, (int(yy.max()) + int(yy.min()) - h)//2), image.height-h)
    overlay = Image.new("RGB", image.size, "#17fabb")
    alpha = (mask * 80).astype(np.uint8)
    alpha[(cv2.dilate(alpha, np.ones((3, 3), np.uint8)) > 0) & ~mask] = 255
    marked = Image.composite(overlay, image, Image.fromarray(alpha))
    zoom = marked.crop((x, y, x+w, y+h))
    bg = Image.new("RGB", SIZE, PAPER)
    phrase = "从近处重新估计杯沿" if wrist else "在台面上找到杯子"
    if comparing:
        phrase = "仅右侧用腕部相机重新估计抓取点" if wrist else "两次抓取采用相同的初始定位"
    d = title(bg, "腕部复核" if wrist else "头部定位", phrase)
    name = "RealSense D405" if wrist else "Orbbec Femto Bolt"
    write(d, 48, 185, f"{name}    /    虚拟机位，待实测标定", 30, DIM)
    if bias:
        write(d, 1296, 185, bias_note(bias), 30, YELLOW, anchor="rm")
    write(d, 1872, 185, "杯子分割结果", 31, GREEN, "bold", "rm")
    paste_fit(bg, marked, 48, 235, 1248, 702)
    paste_fit(bg, zoom, 1346, 235, 526, 346)
    values = [("拟合杯口半径", f"{gate['rim_radius']*1000:.1f} mm"),
              ("杯沿拟合内点", str(gate['rim_inliers']))]
    if wrist:
        delta = result.get("correction_mm")
        if delta is None and "target_grasp_world_m" in result and "head_target_m" in result:
            delta = np.linalg.norm(np.subtract(result["target_grasp_world_m"],result["head_target_m"])) * 1000
        if delta is not None:
            values.append(("抓取点调整量", f"{delta:.2f} mm"))
    elif gate.get("score") is not None:
        values.append(("检测置信度", f"{float(gate['score']):.3f}"))
    for i, (key, value) in enumerate(values):
        yy = 659 + 107 * i
        d.line((1346, yy-54, 1872, yy-54), fill=RULE, width=2)
        write(d, 1346, yy, key, 32, DIM)
        write(d, 1872, yy, value, 43, GREEN if i==2 else WHITE, "number", "rm")
    caption = ("将头部定位结果投影到腕部画面，用 MobileSAM 分割目标，再用深度更新抓取点。"
               if wrist else "Grounding DINO Tiny 检测杯子，MobileSAM 分割轮廓，再用深度估计杯口位置。")
    write(d, 48, 1002, caption, 37)
    return bg


def panel_label(bg, x, y, label, active):
    f = font(27, "bold")
    panel = Image.new("RGBA", (round(f.getlength(label))+42, 50), (6, 20, 24, 220))
    write(ImageDraw.Draw(panel), 21, 24, label, 27, GREEN if active else WHITE, "bold")
    bg.paste(panel, (x, y), panel)


def playback(frame, index, trace, curve, bias):
    bg = Image.new("RGB", SIZE, PAPER)
    row = trace[index]
    phase = row["phase"]
    d = title(bg, "动作回放", PHASES.get(phase, "右臂运动"))
    labels = ("L1 双臂全景", "右手夹爪", "虚拟头部相机   Femto Bolt", "虚拟腕部相机   D405")
    h, w = frame.shape[0]//2, frame.shape[1]//2
    for n, label in enumerate(labels):
        x, y = 48 + n%2 * 782, 122 + n//2 * 446
        i, j = n%2 * w, n//2 * h
        view = cv2.resize(frame[j:j+h, i:i+w], (768, 432), interpolation=cv2.INTER_AREA)
        bg.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (x, y))
        panel_label(bg, x, y+382, label, n>=2)

    x, end = 1641, 1872
    write(d, x, 152, "仿真时间", 29, DIM)
    write(d, x, 216, f"{row['time']:.2f} s", 48, WHITE, "number")
    d.line((x, 280, end, 280), fill=RULE, width=2)
    write(d, x, 338, "杯子抬升", 29, DIM)
    lift = row['lift_m'] * 100
    write(d, x, 405, f"{0 if abs(lift)<.05 else lift:.1f} cm", 52, GREEN, "number")
    # Lift in centimetres, including a marked 4 cm hold criterion.
    y4, points = curve
    d.line((x, 594, end, 594), fill=RULE, width=2)
    for px in range(x, end-4, 14):
        d.line((px, y4, px+6, y4), fill=YELLOW, width=2)
    d.line(points[:index+1], fill=GREEN, width=4)
    px, py = points[index]
    d.ellipse((px-5, py-5, px+5, py+5), fill=GREEN)
    write(d, x, 640, "保持阈值  4 cm", 26, YELLOW)
    d.line((x, 695, end, 695), fill=RULE, width=2)
    write(d, x, 751, "指尖法向力", 29, DIM)
    for n, force in enumerate(row["finger_cup_contact_N"]):
        y = 833 + n*81
        write(d, x, y, f"指 {n+1}", 28, DIM)
        write(d, end, y, f"{force:.2f} N", 34, GREEN if force>.02 else WHITE, "number", "rm")
    write(d, 48, 1038, "L1 厂商模型    /    双相机模拟", 26, DIM)
    if bias:
        write(d, 960, 1038, bias_note(bias), 26, YELLOW, anchor="mm")
    write(d, 1872, 1038, "MuJoCo    /    物理轨迹回放", 26, DIM, anchor="rm")
    return bg


def summary(trace, result, held, final):
    hold = [r for r in trace if r["phase"]=="hold"]
    contacts = sum(min(r["finger_cup_contact_N"]) > .02 for r in hold)
    n = result["hold_frames"]
    bg = Image.new("RGB", SIZE, PAPER)
    d = title(bg, "单次结果", "右手夹起杯子，悬停后放回台面" if result["success"] else "本次抓取未通过全部判据")
    for i, (im, label) in enumerate(((held, "右臂保持高度时"), (final, "回放末帧"))):
        x = 48 + i * 920
        bg.paste(im.resize((904, 509), Image.Resampling.LANCZOS), (x, 151))
        panel_label(bg, x, 610, label, False)
    end_delta = trace[-1]['lift_m']*1000
    stats = (("保持阶段的最低抬升", f"{result['min_hold_lift_m']*100:.2f} cm"),
             ("双指同时接触杯子的采样数", f"{contacts} / {n}"),
             ("杯子末帧与初始高度之差", f"{0 if abs(end_delta)<.005 else end_delta:.2f} mm"))
    for i, (label, number) in enumerate(stats):
        cx = 352 + 608*i
        write(d, cx, 752, label, 32, DIM, anchor="mm")
        write(d, cx, 841, number, 66, GREEN if result["success"] else YELLOW, "number", "mm")
    d.line((48, 936, 1872, 936), fill=RULE, width=2)
    write(d, 48, 1004, f"保持阶段共 {n/FPS:.1f} 秒，按 {FPS} Hz 采样。每个采样点要求杯子抬升超过 4 cm，两个指尖的法向力各超过 0.02 N。", 31)
    return bg


def paired_frame(images, results, traces, index, final=False):
    """Two synchronized close-up views and force/height data from the same indices."""
    bg = Image.new("RGB", SIZE, PAPER)
    phase = traces[0][index]["phase"]
    caption = {"approach": "接近预估位置", "inspect": "停在杯口上方",
               "align": "仅右侧使用腕部估计更新抓取点", "descend": "夹爪下降",
               "close": "闭合夹爪", "lift": "向上提起", "hold": "保持高度",
               "lower": "下降至台面", "release": "松开夹爪", "retreat": "收回机械臂"}
    bias = results[0]["head_x_bias_mm"]
    question = "同一定位偏差下，放回后偏了多少？" if bias else "两种定位方法能否完成抓杯？"
    d = title(bg, "同步对照", question if final else caption.get(phase, "右臂运动"))
    write(d, 48, 155, bias_note(bias), 32, YELLOW if bias else DIM)
    condition = f"同一初态    /    风格 {results[0]['style']}    /    每种方案各 1 次"
    write(d, 1872, 155, condition, 30, DIM, anchor="rm")
    for i, (image, result, trace) in enumerate(zip(images, results, traces)):
        x = 48 + i * 920
        label = "仅头部定位" if i==0 else "头部定位 + 腕部复核"
        color = GREEN if i else WHITE
        write(d, x, 238, label, 36, color, "bold")
        if final:
            msg = "抓杯通过" if result["success"] else "抓杯未通过"
            write(d, x+833, 238, msg, 32, GREEN if result["success"] else YELLOW, "bold","rm")
        else:
            write(d, x+833, 238, f"{trace[index]['time']:.2f} s", 31, DIM, "number", "rm")
        bg.paste(image.resize((904,509), Image.Resampling.BILINEAR), (x, 286))
        def offset(row):
            return 1000*np.linalg.norm(np.subtract(row["cup"][:2], result["cup_start"][:2]))
        if final:
            holds=[r for r in trace if r["phase"]=="hold"]
            both=sum(min(r['finger_cup_contact_N'])>.02 for r in holds)
            stats = (("悬停期最低抬升", f"{result['min_hold_lift_m']*100:.2f} cm"),
                     ("放回后相对起点的水平位移", f"{offset(trace[-1]):.2f} mm"))
        else:
            lift = trace[index]["lift_m"]*100
            stats = (("杯子抬升", f"{0 if abs(lift)<.05 else lift:.1f} cm"),
                     ("杯子相对初始位置的水平位移", f"{offset(trace[index]):.2f} mm"))
        for n,(key,value) in enumerate(stats):
            dx = x + n * 390
            write(d, dx, 864, key, 29, DIM)
            write(d, dx, 930, value, 47, color, "number")
    d.line((48, 983, 1872, 983), fill=RULE, width=2)
    velocity_note = "左侧 J5 速度峰值超过整机 URDF 标注值，抓杯判据单独计算。" if results[0].get("max_qvel", [0]*18)[13] > .2 else "两种方案各运行一次。"
    note = ("画面定格在悬停阶段。位移取自放回后的末帧。" + velocity_note
            if final else "同步回放    /    两次仿真采用相同的头部估计和控制器，只有右侧在下降前用腕部相机复核。")
    write(d, 48, 1031, note, 29, DIM)
    return bg


def compare(emit, control, run, head_card, wrist_card, wrist_at):
    dirs = [control, run]
    results = [read(p/"result.json") for p in dirs]
    traces = [read(p/"trace.json") for p in dirs]
    if [r["mode"] for r in results] != ["head","dual"]:
        raise ValueError("Expected head and dual runs")
    for key in ("input_scene_sha256","scene_seed","layout","style","head_x_bias_mm"):
        if results[0][key] != results[1][key]:
            raise ValueError(f"Incompatible comparison, different {key}")
    gates = [read(p / "head/gate.json") for p in dirs]
    for key in ("rgb_sha256", "depth_sha256", "snapshot_qpos_sha256"):
        if gates[0][key] != gates[1][key]:
            raise ValueError(f"Different initial camera inputs or pose: {key}")
    if not np.allclose(results[0]["head_target_m"],results[1]["head_target_m"],rtol=0,atol=1e-5):
        raise ValueError("The initial estimates differ by more than 0.01 mm")
    if any([(r["phase"],round(r["time"],5)) for r in t] !=
           [(r["phase"],round(r["time"],5)) for r in traces[0]] for t in traces[1:]):
        raise ValueError("The two replays are not synchronized")
    selected = [i for i, r in enumerate(traces[0]) if r["phase"] == "hold"]
    middle = selected[len(selected)//2]
    sources = [cv2.VideoCapture(str(p / "replay.mp4")) for p in dirs]
    try:
        if any(not s.isOpened() or abs(s.get(cv2.CAP_PROP_FPS)-FPS)>.01 for s in sources):
            raise ValueError("Each comparison needs a 20 fps replay.mp4")
        emit(head_card, 3.5)
        for index in range(len(traces[0])):
            if index == wrist_at:
                emit(wrist_card, 4)
            images = []
            for side, cap in enumerate(sources):
                ok, frame = cap.read()
                if not ok or frame.shape[:2] not in [(1080,1920),(720,1280),(540,960)]:
                    raise ValueError(f"Unexpected replay frame {index}")
                if side == 1 or frame.shape[:2] != (540, 960):
                    frame = frame[:frame.shape[0]//2,frame.shape[1]//2:]
                images.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
            if index == middle:
                held = images
            emit(paired_frame(images, results, traces, index))
        if any(s.read()[0] for s in sources):
            raise ValueError("Extra comparison frames")
        emit(paired_frame(held, results, traces, middle, final=True),4)
    finally:
        for s in sources:
            s.release()


def compose(run, out, ffmpeg, control=None, only=False):
    check_robot(run)
    if control:
        check_robot(control)
    result, trace = read(run / "result.json"), read(run / "trace.json")
    if result.get("mode", "dual") != "dual":
        raise ValueError("A dual-camera run is required")
    wrist_time = read(run / "wrist/gate.json")["time"]
    wrist_at = min(range(len(trace)), key=lambda i: abs(trace[i]["time"] - wrist_time))
    if abs(trace[wrist_at]["time"]-wrist_time) > 1/FPS:
        raise ValueError("Wrist observation outside the recorded motion")
    hold_ids = [i for i, row in enumerate(trace) if row["phase"] == "hold"]
    if len(hold_ids) != result["hold_frames"] or not hold_ids:
        raise ValueError("Unexpected hold samples")
    bias = result.get("head_x_bias_mm", 0)
    head_card = perception(run / "head", result, bias, only)
    wrist_card = perception(run / "wrist", result, bias, only)
    # Prepare the height trace once, including long trials that use slower joint limits.
    heights = np.asarray([r["lift_m"]*100 for r in trace])
    scale = max(10., 1.08*heights.max())
    xs = np.linspace(1641, 1872, len(trace))
    ys = 594 - np.clip(heights/scale, -.08, 1)*123
    curve = (594-4/scale*123, list(zip(xs.tolist(), ys.tolist())))
    source = run / "replay.mp4"
    if out.resolve() == source.resolve() or (control and out.resolve() == (control/"replay.mp4").resolve()):
        raise ValueError("Output would overwrite the source")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > .01:
        raise ValueError(f"Expected a {FPS} fps replay at {source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.mp4")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset",
           "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def emit(image, seconds=1/FPS):
            nonlocal count
            data = image.tobytes()
            for _ in range(round(FPS*seconds)):
                proc.stdin.write(data)
                count += 1

        def standard():
            for index in range(len(trace)):
                ok, frame = cap.read()
                if not ok or frame.shape[:2] not in ((1080, 1920), (720, 1280), (540, 960)):
                    raise ValueError(f"Missing or invalid replay frame {index}")
                h, w = frame.shape[0]//2, frame.shape[1]//2
                if index == 0:
                    hero, overview = run / "hero.png", run / "overview.png"
                    intro = Image.open(hero) if hero.exists() else Image.fromarray(cv2.cvtColor(frame[:h,:w], cv2.COLOR_BGR2RGB))
                    emit(cover(intro, Image.open(overview) if overview.exists() else None, bias), 3.5)
                    emit(head_card, 4.5)
                if index == wrist_at:
                    emit(wrist_card, 4.5)
                if index == hold_ids[len(hold_ids)//2]:
                    held = Image.fromarray(cv2.cvtColor(frame[:h, w:], cv2.COLOR_BGR2RGB))
                emit(playback(frame, index, trace, curve, bias))
            if cap.read()[0]:
                raise ValueError("Replay contains extra frames")
            final = Image.fromarray(cv2.cvtColor(frame[:h, w:], cv2.COLOR_BGR2RGB))
            emit(summary(trace, result, held, final), 4.5)

        try:
            if not only:
                standard()
            if control:
                cap.release()
                compare(emit, control, run, head_card, wrist_card, wrist_at)
        finally:
            cap.release()
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError(f"FFmpeg exited {proc.returncode}")
    tmp.replace(out)
    print(f"{out} | {count} frames | {count/FPS:.2f} s | 1920x1080 @ {FPS} fps")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--ffmpeg", default=executable())
    cli.add_argument("--compare-head", type=Path, help="Append the matched head-only control comparison")
    cli.add_argument("--compare-only", action="store_true", help="Export just the matched comparison")
    args = cli.parse_args()
    if not args.ffmpeg:
        cli.error("Install imageio-ffmpeg or supply --ffmpeg PATH")
    if args.compare_only and not args.compare_head:
        cli.error("--compare-only requires --compare-head HEAD_DIR")
    compose(args.run, args.out, args.ffmpeg, args.compare_head, args.compare_only)
