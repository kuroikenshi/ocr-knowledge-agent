"""
OCR Knowledge Agent — Web UI

Flask + SSE real-time screenshot feedback viewer.
    python web_ui.py
    → open http://localhost:8088
    → click "Capture" or press Ctrl+Alt+Shift+C
"""
import hashlib
import io
import json
import logging
import os
import queue
import threading
import time
import uuid
from datetime import datetime
from typing import Optional

import flask
from flask import Flask, Response, request, jsonify, send_file

from config import load_config
from window_monitor import get_foreground_window
from screen_capture import capture_window
from ocr_engine import ocr_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── Disk cache ───────────────────────────────────────────────

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capturedCache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ── In-memory state ──────────────────────────────────────────

MAX_ENTRIES = 50
DEDUP_HASHES = 50  # remember last N image hashes for dedup

entries: list = []
sse_listeners: list = []
entry_id_counter = 0
ocr_ready = False
hotkey_ok = False
active_ocr_jobs = 0
_recent_hashes: list = []  # image hashes of recent captures for dedup


def push_event(event_type: str, data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False)
    dead = []
    for q in sse_listeners:
        try:
            q.put_nowait(f"event: {event_type}\ndata: {payload}\n\n")
        except Exception:
            dead.append(q)
    for q in dead:
        sse_listeners.remove(q)


# ── Capture worker ───────────────────────────────────────────

_hotkey_queue: queue.Queue = queue.Queue()


# ── OCR queue: max 3 concurrent, prevents CPU overload ──────

_ocr_jobs: queue.Queue = queue.Queue()
_ocr_slots = threading.Semaphore(3)  # at most 3 OCR jobs at once


def ocr_worker() -> None:
    """OCR thread worker — consumes from queue, up to 3 running concurrently."""
    while True:
        job = _ocr_jobs.get()
        if job is None:
            break
        eid, img = job

        _ocr_slots.acquire()  # wait for a free slot
        t = threading.Thread(target=_run_one_ocr, args=(eid, img), daemon=True)
        t.start()


def _image_hash(img) -> str:
    """Fast image hash for dedup — resize to tiny thumbnail then MD5."""
    tiny = img.copy()
    tiny.thumbnail((32, 32))
    return hashlib.md5(tiny.tobytes()).hexdigest()


def _run_one_ocr(eid: int, img) -> None:
    """Run OCR for one capture, then release the slot."""
    global active_ocr_jobs
    active_ocr_jobs += 1

    try:
        file_id = uuid.uuid4().hex[:12]

        # Check dedup BEFORE OCR
        im_hash = _image_hash(img)
        if im_hash in _recent_hashes:
            _update_entry(eid, file_id=file_id, status="duplicate",
                          text="(duplicate — skipped OCR)")
            # Still save thumbnail so card has something to show
            _save_images(img, file_id)
            _ocr_slots.release()
            active_ocr_jobs -= 1
            return

        _recent_hashes.append(im_hash)
        if len(_recent_hashes) > DEDUP_HASHES:
            _recent_hashes.pop(0)

        # Save images to disk
        _save_images(img, file_id)
        _update_entry(eid, file_id=file_id, status="ocr_ing")

        # OCR
        text = ocr_image(img)
        _update_entry(eid, status="done", text=text[:500] if text else "(no text)")

        push_event("capture_done", {"id": eid})

    except Exception as e:
        logger.exception("OCR error")
        _update_entry(eid, status="error", text=str(e)[:200])
    finally:
        active_ocr_jobs -= 1
        _ocr_slots.release()


def _save_images(img, file_id: str) -> None:
    """Save full and thumbnail images to disk under capturedCache/."""
    # Thumbnail (150px wide)
    thumb = img.copy()
    ratio = 150 / img.width
    thumb = thumb.resize((150, int(img.height * ratio)))
    thumb.save(os.path.join(CACHE_DIR, f"{file_id}_thumb.jpg"), format="JPEG", quality=55)

    # Full image (quality 80 — good enough for modal)
    img.save(os.path.join(CACHE_DIR, f"{file_id}.jpg"), format="JPEG", quality=80)


def capture_worker() -> None:
    """Fast capture loop — takes screenshot, enqueues for OCR, moves on."""
    global entry_id_counter
    config = load_config()
    max_width = config.get("capture", {}).get("max_image_width", 1920)

    while True:
        try:
            trigger = _hotkey_queue.get(timeout=60)
        except queue.Empty:
            continue

        entry_id_counter += 1
        eid = entry_id_counter
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_id = uuid.uuid4().hex[:12]

        # Create card immediately
        entries.insert(0, {
            "id": eid, "time": now, "file_id": file_id,
            "text": "", "status": "capturing",
        })
        if len(entries) > MAX_ENTRIES:
            entries.pop()
        _push_list_update()

        try:
            hwnd = get_foreground_window()
            img = capture_window(hwnd, max_width=max_width)
            if img is None:
                _update_entry(eid, status="error", text="Window capture failed")
                continue

            # Enqueue for OCR, mark as queued
            _update_entry(eid, status="queued", text="")
            _ocr_jobs.put((eid, img))

        except Exception as e:
            logger.exception("Capture error")
            _update_entry(eid, status="error", text=str(e)[:200])


def _update_entry(eid: int, **kwargs) -> None:
    for e in entries:
        if e["id"] == eid:
            e.update(kwargs)
            break
    _push_list_update()


def _push_list_update() -> None:
    data = []
    for e in entries[:MAX_ENTRIES]:
        data.append({
            "id": e["id"], "time": e["time"],
            "file_id": e.get("file_id", ""),
            "text": e.get("text", "")[:200],
            "status": e.get("status", "unknown"),
        })
    push_event("list_update", {"entries": data})


# ── Global hotkey ────────────────────────────────────────────

def cpu_monitor() -> None:
    """Push CPU usage + active OCR count every second."""
    import psutil
    while True:
        try:
            cpu = psutil.cpu_percent(interval=0.1)
            data = {
                "cpu": round(cpu, 1),
                "ocr_jobs": active_ocr_jobs,
                "ocr_queue": _ocr_jobs.qsize(),
                "ocr_ready": ocr_ready,
                "hotkey_ok": hotkey_ok,
            }
            push_event("cpu", data)
        except Exception:
            pass
        time.sleep(1)


def hotkey_listener() -> None:
    """Simple global hotkey using 'keyboard' library."""
    global hotkey_ok
    try:
        import keyboard
        keyboard.add_hotkey("ctrl+alt+shift+c", lambda: _hotkey_queue.put("capture"))
        hotkey_ok = True
        logger.info("Hotkey registered: Ctrl+Alt+Shift+C")
        push_event("status", {"ocr_ready": ocr_ready, "hotkey_ok": True})
        keyboard.wait()
    except ImportError:
        logger.warning("keyboard library not installed — use web button instead")
    except Exception as e:
        logger.warning("Hotkey unavailable (may need admin): %s", e)


# ── Flask routes ─────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OCR Knowledge Agent</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:"Microsoft YaHei",sans-serif;background:#0d1117;color:#c9d1d9;min-height:100vh}
.header{background:#161b22;border-bottom:1px solid #30363d;padding:14px 24px;position:sticky;top:0;z-index:10;display:flex;align-items:center;justify-content:space-between}
.header h1{font-size:18px;color:#58a6ff}
.header .actions{display:flex;gap:12px;align-items:center}
.header .hint{font-size:12px;color:#8b949e}
.btn{padding:8px 18px;border-radius:6px;border:1px solid #30363d;background:#21262d;color:#c9d1d9;cursor:pointer;font-size:13px;font-family:inherit}
.btn:hover{background:#30363d;border-color:#58a6ff}
.btn-capture{background:#1f6feb22;border-color:#1f6feb;color:#58a6ff;font-weight:bold}
.btn-capture:hover{background:#1f6feb44}
.container{max-width:900px;margin:0 auto;padding:20px}
.empty{text-align:center;padding:80px 20px;color:#484f58}
.empty p{margin-top:12px;font-size:14px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;margin-bottom:10px;display:flex;overflow:hidden;transition:border-color .2s}
.card:hover{border-color:#58a6ff}
.card .thumb{width:150px;min-height:80px;background:#0d1117;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;border-right:1px solid #30363d}
.card .thumb img{width:100%;display:block}
.card .thumb .placeholder{color:#30363d;font-size:28px}
.card .info{padding:12px 16px;flex:1;min-width:0}
.card .info .time{font-size:12px;color:#8b949e;margin-bottom:4px}
.card .info .text{font-size:13px;color:#c9d1d9;line-height:1.5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.badge{font-size:11px;padding:2px 8px;border-radius:10px;display:inline-block;margin-bottom:6px;font-weight:bold}
.badge-capturing{background:#1f2430;color:#8b949e}
.badge-queued{background:#1f2430;color:#d2991d}
.badge-ocr_ing{background:#1a2332;color:#58a6ff}
.badge-duplicate{background:#1f2430;color:#6e7681}
.badge-done{background:#1a2a1f;color:#3fb950}
.badge-error{background:#2a1a1a;color:#f85149}
.modal{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,.88);z-index:100;justify-content:center;align-items:center}
.modal.show{display:flex}
.modal img{max-width:95vw;max-height:88vh;border-radius:4px}
.modal .close{position:fixed;top:16px;right:24px;font-size:32px;color:#fff;cursor:pointer;width:44px;height:44px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:rgba(255,255,255,.1)}
.modal .close:hover{background:rgba(255,255,255,.25)}
.modal .caption{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);color:#8b949e;font-size:13px;background:rgba(0,0,0,.6);padding:6px 16px;border-radius:12px;max-width:80vw}
.badge-pulse{font-size:11px;font-weight:normal;padding:2px 8px;border-radius:10px;margin-left:8px;background:#1a2332;color:#58a6ff;animation:pulse 1.5s infinite}
.badge-ok{background:#1a2a1f;color:#3fb950;animation:none}
.badge-warn{background:#2a1f1a;color:#d2991d;animation:none}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.cpu-meter{display:inline-flex;align-items:center;gap:6px;margin-right:12px}
.cpu-bar-bg{display:inline-block;width:48px;height:10px;background:#21262d;border-radius:5px;overflow:hidden}
.cpu-bar{display:block;height:100%;border-radius:5px;transition:width .3s,background .3s}
.cpu-bar.low{background:#3fb950}
.cpu-bar.mid{background:#d2991d}
.cpu-bar.high{background:#f85149}
.cpu-text{font-size:11px;color:#8b949e;width:32px;text-align:right}
.ocr-jobs{font-size:10px;color:#58a6ff;min-width:16px;text-align:center}
.ocr-queue{font-size:10px;color:#d2991d;min-width:16px;text-align:center}
</style>
</head>
<body>

<div class="header">
  <h1>OCR Knowledge Agent <span id="ocr-badge" class="badge-pulse">loading OCR...</span></h1>
  <div class="actions">
    <span id="cpu-meter" class="cpu-meter" title="CPU usage / active OCR jobs">
      <span class="cpu-bar-bg"><span id="cpu-bar" class="cpu-bar" style="width:0%"></span></span>
      <span id="cpu-text" class="cpu-text">--%</span>
      <span id="ocr-jobs" class="ocr-jobs"></span>
      <span id="ocr-queue" class="ocr-queue"></span>
    </span>
    <span id="hotkey-hint" class="hint">Ctrl+Alt+Shift+C or</span>
    <button id="btn-capture" class="btn btn-capture" onclick="capture()" disabled>Please wait...</button>
  </div>
</div>

<div class="container" id="list"></div>

<div class="modal" id="modal">
  <div class="close" onclick="closeModal()">&#x2715;</div>
  <img id="modal-img" src="">
  <div class="caption" id="modal-caption"></div>
</div>

<script>
let allEntries = [];
const labels = {capturing:"Capturing...",queued:"Queued...",ocr_ing:"OCR running...",duplicate:"Skipped (duplicate)",done:"Done",error:"Failed"};
const badgeCls = {capturing:"badge-capturing",queued:"badge-queued",ocr_ing:"badge-ocr_ing",duplicate:"badge-duplicate",done:"badge-done",error:"badge-error"};

function closeModal(){document.getElementById("modal").classList.remove("show");document.getElementById("modal-img").src=""}
document.getElementById("modal").addEventListener("click",function(e){if(e.target===this)closeModal()});
document.addEventListener("keydown",function(e){if(e.key==="Escape")closeModal()});

function openModal(id){
  const e=allEntries.find(x=>x.id===id);
  if(!e||!e.file_id)return;
  document.getElementById("modal-img").src="/cache/"+e.file_id+".jpg";
  document.getElementById("modal-caption").textContent=e.time+" | "+(e.text||"").substring(0,120);
  document.getElementById("modal").classList.add("show");
}

function capture(){
  fetch("/api/capture",{method:"POST"}).then(r=>r.json()).then(d=>console.log("capture:",d));
}

function render(){
  const c=document.getElementById("list");
  if(!allEntries.length){
    c.innerHTML='<div class="empty"><p>^^<br><br>Click <b>Capture</b> or press <b>Ctrl+Alt+Shift+C</b></p></div>';
    return;
  }
  let h="";
  for(const e of allEntries.slice(0,50)){
    h+='<div class="card">'
      +'<div class="thumb" onclick="openModal('+e.id+')">'
      +(e.file_id?'<img src="/cache/'+e.file_id+'_thumb.jpg">':'<span class="placeholder">...</span>')
      +'</div>'
      +'<div class="info">'
      +'<span class="badge '+(badgeCls[e.status]||"")+'">'+(labels[e.status]||e.status)+'</span>'
      +'<div class="time">'+e.time+'</div>'
      +'<div class="text">'+(e.text||(e.status==="done"?"(no text)":"..."))+'</div>'
      +'</div></div>';
  }
  c.innerHTML=h;
}

function updateStatus(data){
  const badge=document.getElementById("ocr-badge");
  const hint=document.getElementById("hotkey-hint");
  const btn=document.getElementById("btn-capture");

  if(data.ocr_ready){
    badge.textContent="ready";
    badge.className="badge-ok";
    btn.disabled=false;
    btn.textContent="Capture";
  }
  if(data.hotkey_ok){
    hint.textContent="Ctrl+Alt+Shift+C or";
  } else if(data.ocr_ready) {
    hint.textContent="(no hotkey)";
  }
}

function updateCPU(data){
  const bar=document.getElementById("cpu-bar");
  const txt=document.getElementById("cpu-text");
  const jobs=document.getElementById("ocr-jobs");
  const queue=document.getElementById("ocr-queue");
  bar.style.width=data.cpu+"%";
  bar.className="cpu-bar "+(data.cpu<40?"low":data.cpu<70?"mid":"high");
  txt.textContent=data.cpu+"%";
  jobs.textContent=data.ocr_jobs>0?"x"+data.ocr_jobs:"";
  queue.textContent=data.ocr_queue>0?"+"+data.ocr_queue:"";
  if(data.ocr_ready!==undefined) updateStatus(data);
}

const es=new EventSource("/stream");
es.addEventListener("cpu",function(e){updateCPU(JSON.parse(e.data))});
es.addEventListener("status",function(e){updateStatus(JSON.parse(e.data))});
es.addEventListener("list_update",function(e){allEntries=JSON.parse(e.data).entries;render()});
es.addEventListener("capture_done",function(e){console.log("done:",JSON.parse(e.data).id)});
es.onerror=function(){console.log("SSE reconnect...")};
</script>
</body>
</html>"""


@app.route("/")
def index():
    return HTML_TEMPLATE


@app.route("/stream")
def stream():
    q = queue.Queue()
    sse_listeners.append(q)

    def generate():
        # Send current status first
        status = {"ocr_ready": ocr_ready, "hotkey_ok": hotkey_ok}
        yield f"event: status\ndata: {json.dumps(status)}\n\n"

        current = {"entries": []}
        for e in entries[:MAX_ENTRIES]:
            current["entries"].append({
                "id": e["id"], "time": e["time"],
                "file_id": e.get("file_id", ""),
                "text": e.get("text", "")[:200],
                "status": e.get("status", "unknown"),
            })
        yield f"event: list_update\ndata: {json.dumps(current, ensure_ascii=False)}\n\n"

        while True:
            try:
                msg = q.get(timeout=30)
                yield msg
            except queue.Empty:
                yield ": keepalive\n\n"

    response = Response(generate(), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.route("/cache/<path:filename>")
def serve_cache(filename):
    """Serve cached screenshot images from disk."""
    path = os.path.join(CACHE_DIR, os.path.basename(filename))
    if not os.path.exists(path):
        return "not found", 404
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/capture", methods=["POST"])
def api_capture():
    _hotkey_queue.put("capture")
    return jsonify({"ok": True, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


# ── Main ─────────────────────────────────────────────────────

def main():
    global ocr_ready
    logger.info("Pre-loading OCR model (this takes ~15s on first run)...")
    try:
        from ocr_engine import get_ocr
        get_ocr(lang="ch")  # force model load now
        ocr_ready = True
        logger.info("OCR model ready")
    except Exception as e:
        logger.error("OCR pre-load failed: %s", e)

    # CPU monitor (pushes CPU% + active OCR count every 1s)
    threading.Thread(target=cpu_monitor, daemon=True, name="CPUMonitor").start()

    # Hotkey thread
    threading.Thread(target=hotkey_listener, daemon=True, name="Hotkey").start()

    # Capture worker thread (fast — just screenshots)
    threading.Thread(target=capture_worker, daemon=True, name="CaptureWorker").start()

    # OCR dispatcher (feeds jobs to worker pool, max 3 concurrent via Semaphore)
    threading.Thread(target=ocr_worker, daemon=True, name="OCRDispatcher").start()

    logger.info("Starting at http://localhost:8088")
    app.run(host="0.0.0.0", port=8088, debug=False, threaded=True)


if __name__ == "__main__":
    main()
