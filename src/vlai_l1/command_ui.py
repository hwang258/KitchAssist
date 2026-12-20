"""Local-only L1 kitchen console. Start with the simulation Python environment.

    python command_ui.py --examples fridge01 faucet01

On the workstation, forward a local port to 127.0.0.1:8871 on the server.
Each submitted command runs as a separate experiment. No ROS or hardware I/O.
"""
import argparse
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from intent import parse


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "interactive"
TOKEN = secrets.token_hex(24)
FILES = {"head": "head/overlay.png", "wrist": "wrist/overlay.png",
         "cup": "replay.mp4", "fixture": "fixture_raw.mp4"}
FIELDS = ("text", "task", "action")
JOBS = {}
LOCK = threading.Lock()
WAITING = queue.Queue(maxsize=3)


def local_file(folder, name):
    path = folder / name
    return path if path.resolve() == path and path.is_file() else None


def read_text(folder, name, limit):
    try:
        path = local_file(folder, name)
        if path:
            with path.open(encoding="utf-8") as f:
                return f.read(limit)
    except (OSError, UnicodeError, RuntimeError):
        pass
    return ""


def read_json(folder, name):
    try:
        data = json.loads(read_text(folder, name, 131072))
        if isinstance(data, dict):
            return data
    except (ValueError, RecursionError):
        pass
    return {}


def summary(job):
    folder = job["path"]
    item = {k: job[k] for k in (*FIELDS, "id", "state", "example", "message")}
    if job["state"] == "running":
        item["message"] = read_text(folder, "status.txt", 140).strip() or "正在初始化仿真环境"
    if job.get("started"):
        item["seconds"] = round(job.get("ended", time.monotonic()) - job["started"])
    finished = job["state"] == "finished"
    if finished:
        result = read_json(folder, "result.json")
        item["success"] = result.get("success") is True
        for key in ("open_min", "closed_max", "min_hold_lift_m"):
            val = result.get(key)
            if type(val) in (float, int) and math.isfinite(val):
                item[key] = val
    item["files"] = {}
    for label, name in FILES.items():
        if name.endswith(".mp4") and not finished:
            continue
        try:
            path = local_file(folder, name)
            if path and path.stat().st_size:
                item["files"][label] = "/media/" + item["id"] + "/" + label
        except (OSError, RuntimeError):
            pass
    return item


def add_example(name):
    folder = (ROOT / name).resolve()
    if not folder.is_relative_to(ROOT) or folder == ROOT or not folder.is_dir():
        raise ValueError("示例必须位于 vlai_l1 的子目录")
    cmd = read_json(folder, "command.json")
    if not all(isinstance(cmd.get(k), str) for k in FIELDS):
        raise ValueError(f"示例 {name} 缺少有效的 command.json")
    if not isinstance(read_json(folder, "result.json").get("success"), bool):
        raise ValueError(f"示例 {name} 缺少有效的 result.json")
    uid = secrets.token_hex(10)
    JOBS[uid] = dict({k: cmd[k] for k in FIELDS}, id=uid, path=folder, example=True,
                     state="finished", message="")


def worker():
    while True:
        job = WAITING.get()
        try:
            with LOCK:
                job.update(state="running", started=time.monotonic())
            log = OUT / (job["id"] + ".log")
            with log.open("xb") as f:
                proc = subprocess.run(
                    [sys.executable, "-u", "command.py", "--text", job["text"],
                     "--out", str(job["path"])],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
            result = read_json(job["path"], "result.json")
            if not isinstance(result.get("success"), bool) or (proc.returncode and result["success"]):
                raise RuntimeError(f"command.py exit={proc.returncode}, missing or invalid result")
            with LOCK:
                job.update(state="finished", ended=time.monotonic())
        except Exception as e:
            print(job["id"], repr(e), flush=True)
            with LOCK:
                job.update(state="failed", message="仿真中断，请查看服务器上的运行日志。", ended=time.monotonic())
        finally:
            WAITING.task_done()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def trusted(self, post=False):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        navigation = not post and self.path == "/" and self.headers.get("Sec-Fetch-Mode") == "navigate"
        return bool(re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
                    and (navigation or self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site"))
                    and (navigation or origin == "http://" + host or (not post and not origin))
                    and (not post or self.headers.get("X-L1-Token") == TOKEN))

    def headers_for(self, code, kind, size, **extra):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
            "default-src 'none'; script-src 'nonce-" + TOKEN + "'; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self'; media-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'")
        for k, v in extra.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for(code, "application/json; charset=utf-8", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_POST(self):
        if not self.trusted(True):
            return self.reply(403, {"error": "请刷新本地页面后重试。"})
        if self.path != "/api/jobs":
            return self.reply(404, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if (not 0 < n <= 1024 or self.headers.get_content_type() != "application/json"
                    or "Transfer-Encoding" in self.headers):
                raise ValueError()
            data = json.loads(self.rfile.read(n).decode())
            text = data["text"].strip()
            if not text or len(text) > 100 or not text.isprintable() or text.startswith("-"):
                raise ValueError()
            text.encode()
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return self.reply(400, {"error": "请输入一条 100 字以内的厨房指令。"})
        try:
            intent = parse(text)
        except ValueError as e:
            return self.reply(422, {"error": str(e)})
        uid = secrets.token_hex(10)
        job = dict(id=uid, path=OUT/uid, text=text, task=intent["task"], action=intent["action"],
                   state="queued", message="", example=False)
        try:
            with LOCK:
                WAITING.put_nowait(job)
                JOBS[uid] = job
        except queue.Full:
            return self.reply(429, {"error": "已有三条指令等待执行，请稍后再试。"})
        self.reply(202, {"id": uid})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, {})
        if self.path == "/":
            body = HTML.replace("TOKEN_VALUE", TOKEN).encode()
            self.headers_for(200, "text/html; charset=utf-8", len(body))
            if self.command != "HEAD":
                self.wfile.write(body)
            return
        if self.path == "/api/jobs":
            with LOCK:
                records = [v.copy() for v in JOBS.values()]
            records = [r for r in reversed(records) if not r["example"]]+[r for r in records if r["example"]]
            return self.reply(200, [summary(r) for r in records])
        match = re.fullmatch(r"/media/([0-9a-f]{20})/(head|wrist|cup|fixture)", self.path)
        if not match:
            return self.reply(404, {})
        uid, key = match.groups()
        with LOCK:
            record = JOBS.get(uid, {}).copy()
        video = key in ("cup", "fixture")
        if not record or (video and record["state"] != "finished"):
            return self.reply(404, {})
        try:
            path = local_file(record["path"], FILES[key])
            if not path:
                return self.reply(404, {})
            stream = path.open("rb")
        except (OSError, RuntimeError):
            return self.reply(404, {})
        with stream:
            size = os.fstat(stream.fileno()).st_size
            begin, end, status, extra = 0, size - 1, 200, {"Accept_Ranges": "bytes"}
            if "Range" in self.headers:
                parts = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", self.headers["Range"])
                if parts and parts[1]:
                    begin = int(parts[1])
                    end = min(end, int(parts[2])) if parts[2] else end
                elif parts and parts[2]:
                    begin = max(0, size-int(parts[2]))
                else:
                    begin = size
                if begin > end:
                    return self.headers_for(416, "text/plain", 0, Content_Range=f"bytes */{size}")
                status = 206
                extra["Content_Range"] = f"bytes {begin}-{end}/{size}"
            remaining = end-begin+1
            self.headers_for(status, "video/mp4" if video else "image/png", remaining, **extra)
            if self.command == "HEAD":
                return
            stream.seek(begin)
            try:
                while remaining:
                    block = stream.read(min(262144, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (ConnectionResetError, BrokenPipeError):
                pass


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>L1 · 厨房仿真台</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#19372f;background:#f3f5f1;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
button,textarea{font:inherit;color:inherit}button{cursor:pointer;transition:background .15s,border-color .15s}
button:disabled{cursor:wait;opacity:.6}button:focus-visible,textarea:focus-visible{outline:3px solid #33a684;outline-offset:2px}
header{background:#102f29;color:#fff}.wrap{max-width:1480px;padding:0 clamp(16px,4vw,62px);margin:auto}
header .wrap,.row,.brand,.link{display:flex;align-items:center;justify-content:space-between;gap:12px}
header .wrap{min-height:72px}.brand{font-weight:600;font-size:19px}.brand svg{color:#9fe1b9}.brand small{font:13px ui-monospace,monospace;letter-spacing:.08em;color:#c2d6cd;padding-left:18px;border-left:1px solid #517169}
.link{font-size:13px;color:#d8e9e3;gap:9px}.link:before{content:"";display:block;width:8px;height:8px;border-radius:50%;background:#82e5aa}.offline:before{background:#ff9370}
main{display:grid;grid-template-columns:minmax(0,1.94fr) minmax(340px,1fr);gap:clamp(20px,2.5vw,40px);padding:32px 0}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(23px,2.2vw,31px);font-weight:650;line-height:1.36;overflow-wrap:anywhere}
h2{font-size:19px}h3{font-size:15px}.eyebrow{font:600 12px/1.7 ui-monospace,monospace;letter-spacing:.11em;color:#50766a;margin-bottom:5px}
.muted,.note{font-size:13px;color:#64786f}.note{line-height:1.75}.topline{margin-bottom:16px}.panel{border:1px solid #dbe3dd;border-radius:18px;background:white;padding:22px}
.stage{overflow:hidden;border-radius:16px;background:#112824;color:#eef8f2}.screen{position:relative;aspect-ratio:16/9;display:grid;place-items:center;background:radial-gradient(ellipse at 50% 84%,#285548,#0d2421 74%)}
video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:black}.empty{padding:24px;text-align:center;max-width:95%;overflow-wrap:anywhere}.empty p{color:#b9d4cc;font-size:14px}
.empty svg{width:82px;height:82px;color:#a2e4bb}.empty strong{display:block;font-size:19px;margin:10px 0 6px}
.stage .row{padding:13px 17px;font-size:13px;color:#c0d7cc;gap:12px;flex-wrap:wrap}.stage a{color:#a6ebc0;text-decoration:none}
.state,.badge{border-radius:40px;white-space:nowrap;display:inline-block;padding:5px 12px;font-size:13px;background:#dfe7e3;color:#4a655b}
.ok{background:#d2eddd;color:#146142}.bad{background:#ffe1d6;color:#973621}.work{background:#ffedc6;color:#85510b}
#status{margin:13px 0 0;overflow-wrap:anywhere}.metrics{display:flex;flex-wrap:wrap;gap:1px;margin-top:14px;border-radius:13px;overflow:hidden;background:#dae5df}
.metrics:empty{display:none}.metric{padding:13px 18px;background:#fff;flex:1;min-width:126px}.metric span{color:#577267;font-size:13px}
.metric b{font-size:23px;display:block;line-height:1.45;font-variant-numeric:tabular-nums}.views{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px}
.views figure{min-width:0}.views a{display:block;aspect-ratio:16/9;border-radius:12px;overflow:hidden;background:#e4ebe6}.views img{object-fit:contain;display:block;width:100%;height:100%}
figcaption{display:flex;justify-content:space-between;gap:10px;margin:6px 0;font-size:13px}.views-title{margin-top:21px}
textarea{border:1px solid #c8d7ce;border-radius:10px;padding:14px;resize:vertical;display:block;width:100%;font-size:17px;margin:14px 0 10px;min-height:85px;line-height:1.6}
.send{display:flex;align-items:center;justify-content:space-between;width:100%;border:none;padding:12px 16px;color:white;background:#0b634f;border-radius:10px;font-weight:600}.send:hover{background:#094a3d}.send span{font-size:20px;line-height:1}
.shortcuts{margin:18px 0 13px;display:flex;flex-wrap:wrap;gap:7px}.shortcuts button{background:#f2f6f3;border:1px solid #dae4db;border-radius:9px;font-size:13px;padding:7px 10px}
.shortcuts button:hover,.job:hover{background:#e0f2e6;border-color:#89bda5}.shortcuts-title{margin-top:20px}.shortcuts-title+.shortcuts{margin-top:8px}
#error{font-size:14px;margin-top:10px;color:#a93822}#error:empty{display:none}.history{margin-top:23px}
.job{margin-top:9px;display:flex;gap:12px;width:100%;align-items:center;text-align:left;padding:12px 13px;border:1px solid #d8e3db;border-radius:12px;background:#fff}
.job[aria-current=true]{border-color:#137962;box-shadow:0 0 0 1px #137962;background:#f5fcf7}.job .entry{min-width:0;flex:1;overflow-wrap:anywhere;line-height:1.5}
.entry strong{display:block;font-size:15px}.entry small{color:#72877d;font-size:12px}.badge{font-size:12px;padding:4px 9px}
#jobs{max-height:470px;overflow:auto;padding:1px 2px 4px}.footer{padding:14px 0 24px;border-top:1px solid #d3dfd7;display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap;color:#60756c;font-size:12px}
[hidden]{display:none!important}@media(max-width:890px){main{grid-template-columns:1fr;padding:20px 0}.brand small{display:none}.panel{padding:16px}.shortcuts button{padding:8px}.entry strong{font-size:14px}}
@media(max-width:490px){.views{grid-template-columns:1fr}.empty svg{width:46px;height:46px}.empty strong{font-size:16px}.stage .row{font-size:12px}.brand{font-size:16px}header .wrap{min-height:58px}.link{font-size:12px}.topline{align-items:flex-start}}
</style></head>
<body>
<svg style="display:none" xmlns="http://www.w3.org/2000/svg"><symbol id="arm" viewBox="0 0 48 48">
<g stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" fill="none">
<path d="M4 42h25M9 42l2-7a5 5 0 0 1 5-4h4l4 11M12 32L8 16M19 31l-3-14M17 10l14 8M14 17l14 7"/>
<circle cx="12" cy="13" r="5.6"/><circle cx="33" cy="22" r="4.8"/><path d="M33 27v5m-6 7v-6h12v6m-9 0h-3m9 0h3"/></g></symbol></svg>
<header><div class="wrap"><div class="brand"><svg width="40" height="40"><use href="#arm"/></svg>厨房仿真台 <small>VLAI L1 &nbsp; / &nbsp; ROBOCASA</small></div><div class="link" id="link">连接中</div></div></header>
<div class="wrap"><main><section>
<div class="row topline"><div><div class="eyebrow" id="kicker">VLAI L1 · U 型厨房</div><h1 id="title">选择一条厨房指令</h1></div>
<span id="state" class="state">待命</span></div>
<div class="stage"><div class="screen"><div class="empty" id="empty"><svg><use href="#arm"/></svg>
<strong id="phase">等待指令</strong><p id="message">输入指令，或选择下方的记录查看回放。</p></div>
<video hidden muted controls playsinline id="movie" preload="metadata" aria-label="物理仿真回放"></video></div>
<div class="row"><span>上排　全景 · 夹爪特写　　下排　头部 · 右腕</span><a hidden id="download" download>下载回放 ↓</a></div></div>
<p id="status" class="note" aria-live="polite"></p><div id="metrics" class="metrics"></div>
<section hidden id="visuals"><div class="row views-title"><h2>双相机观测</h2><span class="muted">点击查看原图</span></div>
<div class="views"><figure id="head" hidden><a target="_blank" rel="noopener"><img alt="头部 RGB-D 观测"></a><figcaption>头部相机 <span>Femto Bolt</span></figcaption></figure>
<figure id="wrist" hidden><a target="_blank" rel="noopener"><img alt="右腕 RGB-D 观测"></a><figcaption>右腕相机 <span>RealSense D405</span></figcaption></figure></div></section>
</section><aside><form id="form" class="panel"><div class="row"><h2><label for="text">让机器人做什么？</label></h2><span id="queue" class="muted">单任务运行</span></div>
<textarea id="text" rows="2" maxlength="100" required placeholder="例如，请把冰箱门打开再关上"></textarea>
<button class="send" id="send" type="submit">运行仿真<span>→</span></button><p role="alert" id="error"></p>
<div class="row shortcuts-title"><h3>快捷指令</h3><span class="muted">点击即运行</span></div>
<div class="shortcuts" id="shortcuts"></div>
<p class="note">每次从独立工位开始。单独执行关闭时，门或水龙头预先打开。水龙头只模拟手柄转动。</p></form>
<div class="history"><div class="row"><h2>运行记录</h2><span id="count" class="muted"></span></div>
<div id="jobs"></div></div></aside></main>
<div class="footer"><span>VLAI L1　/　XArm V10 右臂　·　固定底盘　·　虚拟 RGB-D 相机</span><span>RoboCasa　/　MuJoCo　·　仅仿真</span></div></div>
<script nonce="TOKEN_VALUE">
const $=s=>document.getElementById(s), TOKEN="TOKEN_VALUE";
const task={fridge:"冰箱门",faucet:"水龙头",cup:"杯子"};
const actions={open:"打开",close:"关闭",cycle:"开关",pick:"抓取放回"};
const phrases=["打开冰箱门","关闭冰箱门","请把冰箱门打开再关上","打开水龙头","关闭水龙头","请打开水龙头再关上","拿起杯子再放回去"];
let selection="", signature="", busy=false, generation=0;
function node(tag,txt,cls){const el=document.createElement(tag);el.textContent=txt;if(cls)el.className=cls;return el}
function state(r){
 if(r.state==="queued")return ["排队中","work"];
 if(r.state==="running")return ["运行中","work"];
 if(r.state==="failed")return ["已中断","bad"];
 return r.success?["通过","ok"]:["未通过","bad"];
}
function metric(label,value){let div=node("div","","metric");div.append(node("span",label),node("b",value));$("metrics").append(div)}
function show(r){
 if(!r)return;
 $("title").textContent=r.text;
 $("kicker").textContent=(r.example?"示例回放":"本次运行")+"　/　"+task[r.task]+" · "+actions[r.action];
 const [label,cls]=state(r);$("state").textContent=label;$("state").className="state "+cls;
 const url=r.files.fixture||r.files.cup||"", v=$("movie");
 if(v.getAttribute("src")!==url && (url||v.hasAttribute("src"))){
   v.pause();if(url)v.setAttribute("src",url);else v.removeAttribute("src");v.load();
   if(url){v.muted=true;v.play().catch(()=>{})}
 }
 v.hidden=!url;$("empty").hidden=!!url;$("download").hidden=!url;
 if(url){$("download").href=url;$("download").download="L1_"+r.task+"_"+r.action+"_"+r.id+".mp4"}
 $("phase").textContent=r.state==="running"?"正在仿真 · "+r.seconds+" 秒":r.state==="queued"?"等待前一项任务完成":r.state==="finished"?"本次暂无回放":label;
 $("message").textContent=r.message||(r.state==="queued"?"轮到该指令时会自动启动。":"请查看下方的任务判定。");
 $("status").textContent=(r.action==="close"?"从预设的打开状态开始。":"")+(r.state==="finished"?
  (r.success?"达到任务判据。":"未达到任务判据。")+(r.task==="cup"?"检查抬升、双指接触和放回状态。":"角度由仿真关节读数换算。"):
  r.state==="running"?"相机图像会随进度更新，运行结束后可播放录像。":"");
 $("metrics").replaceChildren();
 if(Number.isFinite(r.open_min))metric("开启保持 · 最小角度",(r.open_min*180/Math.PI).toFixed(2)+"°");
 if(Number.isFinite(r.closed_max))metric("关闭复核 · 最大角度",(r.closed_max*180/Math.PI).toFixed(2)+"°");
 if(Number.isFinite(r.min_hold_lift_m))metric("悬停 · 最低抬升",(r.min_hold_lift_m*100).toFixed(2)+" cm");
 $("visuals").hidden=!r.files.head&&!r.files.wrist;
 for(const k of ["head","wrist"]){
   const box=$(k), img=box.querySelector("img"), src=r.files[k];
   box.hidden=!src;
   if(src&&(img.getAttribute("src")!==src||(img.complete&&!img.naturalWidth))){img.src=src;box.querySelector("a").href=src}
 }
}
function update(list){
 const running=list.some(r=>r.state==="running"), waiting=list.filter(r=>r.state==="queued").length;
 $("link").textContent=running?"仿真器运行中":"服务器已连接";$("link").className="link";
 $("count").textContent=list.length+" 条";
 $("queue").textContent=waiting?waiting+" 条等待中":running?"正在运行":"工位空闲";
 if(!list.some(r=>r.id===selection))selection=list.length?list[0].id:"";
 function select(id){selection=id;update(list)}
 const key=JSON.stringify([selection,list.map(r=>[r.id,r.state,r.success])]);
 if(key!==signature){
  signature=key;const jobs=$("jobs");jobs.replaceChildren();
  if(!list.length)jobs.append(node("p","运行后可在这里切换指令和回放。","note"));
  for(const r of list){
   const btn=node("button","","job"), entry=node("div","","entry"),[label,cls]=state(r);
   btn.setAttribute("aria-current",r.id===selection?"true":"false");
   entry.append(node("strong",r.text),node("small",(r.example?"示例":"本次")+" · "+task[r.task]+" / "+actions[r.action]));
   btn.append(entry,node("span",label,"badge "+cls));btn.onclick=()=>select(r.id);jobs.append(btn)
  }
 }
 show(list.find(r=>r.id===selection));
}
async function refresh(){
 const id=++generation;
 try{const res=await fetch("/api/jobs",{cache:"no-store"});if(!res.ok)throw Error();
   const list=await res.json();if(id===generation)update(list);
 }catch(e){$("link").textContent="连接中断，正在重试";$("link").className="link offline"}
}
async function send(text){
 if(busy)return;busy=true;$("error").textContent="";$("text").value=text;
 for(const el of document.querySelectorAll("form button"))el.disabled=true;
 try{const res=await fetch("/api/jobs",{method:"POST",headers:{"Content-Type":"application/json","X-L1-Token":TOKEN},body:JSON.stringify({text})});
  const reply=await res.json();
  if(!res.ok){$("error").textContent=reply.error||"指令未能提交。";return}
  selection=reply.id;await refresh();$("jobs").scrollTop=0;
  if(innerWidth<891)$("title").scrollIntoView({behavior:"smooth",block:"start"});
 }catch(e){$("error").textContent="未收到提交结果，请先检查运行记录。"}
 finally{busy=false;for(const el of document.querySelectorAll("form button"))el.disabled=false}
}
$("form").onsubmit=e=>{e.preventDefault();send($("text").value.trim())};
$("text").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();$("form").requestSubmit()}};
for(const s of phrases){const b=node("button",s);b.type="button";b.onclick=()=>send(s);$("shortcuts").append(b)}
refresh();setInterval(refresh,1800);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", nargs="*", default=[])
    args = parser.parse_args()
    if OUT.resolve() != OUT:
        raise SystemExit("interactive 不能是符号链接")
    OUT.mkdir(exist_ok=True)
    for example in args.examples:
        add_example(example)
    for previous in sorted(OUT.iterdir()):
        if re.fullmatch(r"[0-9a-f]{20}",previous.name) and previous.is_dir() and not previous.is_symlink():
            if any(local_file(previous,FILES[k]) for k in ("cup","fixture")) and read_json(previous,"result.json"):
                cmd=read_json(previous,"command.json")
                if all(isinstance(cmd.get(k),str) for k in FIELDS):
                    JOBS[previous.name]=dict({k:cmd[k] for k in FIELDS}, id=previous.name, path=previous,
                                             state="finished",message="",example=False)
    with ThreadingHTTPServer(("127.0.0.1", 8871), Handler) as server:
        threading.Thread(target=worker, daemon=True).start()
        print("L1 simulation console http://127.0.0.1:8871/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
