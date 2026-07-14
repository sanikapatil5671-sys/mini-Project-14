"""
Background Removal Pro - One Code Project
----------------------------------------
Single file project for VS Code.
Uses: Python, Flask, HTML, CSS, JavaScript, OpenCV, NumPy, SQLite,
Pandas optional, Matplotlib optional with safe fallback, Tkinter optional desktop mode.

Run:
    python app.py
Desktop:
    python app.py --desktop
"""

import os
import io
import sys
import json
import time
import base64
import sqlite3
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template_string, url_for

APP_NAME = "Background Removal Pro"
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "background_history.db"
MAX_SIDE = 1280
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# -----------------------------------------------------------------------------
# Database helpers
# -----------------------------------------------------------------------------

def db_connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    with db_connect() as con:
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS removals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_name TEXT,
                output_name TEXT,
                width INTEGER,
                height INTEGER,
                foreground_pixels INTEGER,
                background_pixels INTEGER,
                processing_ms INTEGER,
                method TEXT,
                created_at TEXT
            )
            """
        )
        con.commit()


def insert_history(row):
    with db_connect() as con:
        cur = con.cursor()
        cur.execute(
            """
            INSERT INTO removals
            (original_name, output_name, width, height, foreground_pixels, background_pixels,
             processing_ms, method, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["original_name"],
                row["output_name"],
                row["width"],
                row["height"],
                row["foreground_pixels"],
                row["background_pixels"],
                row["processing_ms"],
                row["method"],
                row["created_at"],
            ),
        )
        con.commit()
        return cur.lastrowid


def read_history(limit=15):
    with db_connect() as con:
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        cur.execute("SELECT * FROM removals ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in cur.fetchall()]


def stats_summary():
    with db_connect() as con:
        cur = con.cursor()
        cur.execute("SELECT COUNT(*), COALESCE(AVG(processing_ms),0), COALESCE(SUM(foreground_pixels),0) FROM removals")
        count, avg_ms, fg_sum = cur.fetchone()
        return {"total": count, "avg_ms": round(avg_ms, 1), "fg_sum": int(fg_sum)}

# -----------------------------------------------------------------------------
# Image helpers
# -----------------------------------------------------------------------------

def allowed_file(filename):
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def safe_name(name):
    keep = []
    for ch in name:
        if ch.isalnum() or ch in (".", "_", "-"):
            keep.append(ch)
        else:
            keep.append("_")
    clean = "".join(keep).strip("._")
    return clean or "image"


def read_image_from_upload(file_storage):
    raw = file_storage.read()
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image read failed. Please upload PNG/JPG/WebP/BMP image.")
    return image


def resize_for_speed(image, max_side=MAX_SIDE):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image, scale


def largest_contour_mask(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_mask
    h, w = binary_mask.shape[:2]
    final = np.zeros((h, w), dtype=np.uint8)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours[:3]:
        if cv2.contourArea(c) > (h * w * 0.002):
            cv2.drawContours(final, [c], -1, 255, thickness=-1)
    return final if np.count_nonzero(final) else binary_mask


def create_center_prior_mask(image):
    h, w = image.shape[:2]
    y_grid, x_grid = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    rx, ry = w * 0.42, h * 0.44
    dist = ((x_grid - cx) ** 2) / (rx ** 2) + ((y_grid - cy) ** 2) / (ry ** 2)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[dist <= 1.0] = cv2.GC_PR_FGD
    border = max(4, min(w, h) // 35)
    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD
    return mask


def remove_background_grabcut(image):
    """Main background remover using OpenCV GrabCut and NumPy alpha mask."""
    work, scale = resize_for_speed(image)
    h, w = work.shape[:2]
    mask = create_center_prior_mask(work)
    rect_margin_x = max(2, int(w * 0.07))
    rect_margin_y = max(2, int(h * 0.07))
    rect = (rect_margin_x, rect_margin_y, w - 2 * rect_margin_x, h - 2 * rect_margin_y)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(work, mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        mask = np.zeros((h, w), np.uint8)
        cv2.grabCut(work, mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    kernel_size = max(3, min(h, w) // 180)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=1)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=2)
    alpha = largest_contour_mask(alpha)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    b, g, r = cv2.split(work)
    rgba = cv2.merge([b, g, r, alpha])
    return rgba, alpha


def remove_background_green_screen(image):
    """Optional fast method for green/blue simple backgrounds."""
    work, _ = resize_for_speed(image)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 35, 35])
    upper_green = np.array([95, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    lower_blue = np.array([90, 40, 40])
    upper_blue = np.array([135, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    background = cv2.bitwise_or(green_mask, blue_mask)
    alpha = cv2.bitwise_not(background)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    b, g, r = cv2.split(work)
    rgba = cv2.merge([b, g, r, alpha])
    return rgba, alpha


def image_to_base64_png(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def save_rgba_png(rgba, filename_base):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_name = f"{filename_base}_{timestamp}.png"
    output_path = OUTPUT_DIR / output_name
    ok = cv2.imwrite(str(output_path), rgba)
    if not ok:
        raise RuntimeError("Could not save output image.")
    return output_name, output_path


def make_checkerboard_preview(rgba):
    h, w = rgba.shape[:2]
    size = 18
    y, x = np.indices((h, w))
    board = ((x // size + y // size) % 2) * 45 + 205
    board = np.dstack([board, board, board]).astype(np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
    comp = rgb * alpha + board.astype(np.float32) * (1 - alpha)
    return comp.astype(np.uint8)


def encode_png_array(arr):
    if arr.shape[2] == 3:
        arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        arr_bgr = arr
    ok, buf = cv2.imencode(".png", arr_bgr)
    if not ok:
        raise RuntimeError("Encoding preview failed.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")

# -----------------------------------------------------------------------------
# Pandas and Matplotlib safe optional usage
# This avoids the user's error: matplotlib partially initialized/circular import.
# The Flask app never imports matplotlib during startup. It tries only inside
# the report route, and if Matplotlib is broken, it creates an OpenCV chart.
# -----------------------------------------------------------------------------

def history_dataframe_safe():
    rows = read_history(200)
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except Exception:
        return rows


def chart_with_matplotlib_or_cv():
    rows = read_history(10)
    labels = [str(r["id"]) for r in rows][::-1]
    values = [int(r["processing_ms"]) for r in rows][::-1]
    if not values:
        labels = ["No data"]
        values = [0]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)
        ax.bar(labels, values)
        ax.set_title("Background Removal Processing Time")
        ax.set_xlabel("Recent Image ID")
        ax.set_ylabel("Milliseconds")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        out = io.BytesIO()
        fig.savefig(out, format="png")
        plt.close(fig)
        out.seek(0)
        return out, "matplotlib"
    except Exception as exc:
        width, height = 840, 390
        canvas = np.full((height, width, 3), 245, dtype=np.uint8)
        cv2.putText(canvas, "Processing Time Report", (35, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
        cv2.putText(canvas, "Matplotlib fallback used: app still works", (35, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1)
        max_value = max(values) if max(values) > 0 else 1
        left, bottom, top, right = 70, 330, 105, 800
        cv2.line(canvas, (left, bottom), (right, bottom), (60, 60, 60), 2)
        cv2.line(canvas, (left, bottom), (left, top), (60, 60, 60), 2)
        bar_area = right - left
        gap = 12
        bar_w = max(18, (bar_area - gap * (len(values) + 1)) // max(1, len(values)))
        for i, val in enumerate(values):
            x1 = left + gap + i * (bar_w + gap)
            x2 = x1 + bar_w
            bh = int((bottom - top - 15) * (val / max_value))
            y1 = bottom - bh
            cv2.rectangle(canvas, (x1, y1), (x2, bottom), (70, 125, 210), -1)
            cv2.putText(canvas, str(val), (x1, max(top + 15, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)
            cv2.putText(canvas, labels[i], (x1, bottom + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)
        cv2.putText(canvas, "ms", (20, top + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        ok, buf = cv2.imencode(".png", canvas)
        out = io.BytesIO(buf.tobytes())
        out.seek(0)
        return out, "opencv-fallback"

# -----------------------------------------------------------------------------
# Web UI
# -----------------------------------------------------------------------------

HTML_PAGE = r'''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Background Removal Pro</title>
  <style>
    *{box-sizing:border-box;margin:0;padding:0;font-family:Inter,Segoe UI,Arial,sans-serif}
    body{min-height:100vh;background:radial-gradient(circle at top left,#123b8f 0,#061323 32%,#020617 100%);color:#e5eefb;overflow-x:hidden}
    .glow{position:fixed;width:360px;height:360px;border-radius:50%;filter:blur(90px);opacity:.35;pointer-events:none;animation:float 7s ease-in-out infinite alternate}
    .g1{background:#22d3ee;top:-90px;left:-90px}.g2{background:#a855f7;right:-100px;bottom:30px;animation-delay:1.2s}.g3{background:#10b981;left:35%;bottom:-180px;animation-delay:2.4s}
    @keyframes float{from{transform:translateY(0) scale(1)}to{transform:translateY(35px) scale(1.1)}}
    .wrap{max-width:1180px;margin:auto;padding:30px 18px 60px;position:relative;z-index:1}
    header{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:26px;animation:down .7s ease both}
    @keyframes down{from{opacity:0;transform:translateY(-18px)}to{opacity:1;transform:none}}
    .brand{display:flex;align-items:center;gap:14px}.logo{width:52px;height:52px;border-radius:18px;background:linear-gradient(135deg,#22d3ee,#8b5cf6);display:grid;place-items:center;box-shadow:0 15px 35px rgba(34,211,238,.25);font-size:25px}
    h1{font-size:clamp(28px,5vw,54px);line-height:1.02;letter-spacing:-1.5px}.sub{color:#a7bed7;margin-top:8px;max-width:720px;line-height:1.6}.pill{border:1px solid rgba(255,255,255,.15);background:rgba(255,255,255,.06);padding:10px 15px;border-radius:999px;color:#c6f6ff;white-space:nowrap}
    .hero{display:grid;grid-template-columns:1.05fr .95fr;gap:22px;align-items:stretch}.card{background:linear-gradient(180deg,rgba(255,255,255,.12),rgba(255,255,255,.055));border:1px solid rgba(255,255,255,.14);border-radius:26px;box-shadow:0 24px 80px rgba(0,0,0,.35);backdrop-filter:blur(18px)}
    .upload{padding:24px;animation:up .7s ease both}.preview{padding:24px;animation:up .85s ease both}@keyframes up{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
    .drop{min-height:330px;border:2px dashed rgba(125,211,252,.45);border-radius:24px;display:grid;place-items:center;text-align:center;padding:24px;background:rgba(2,6,23,.35);transition:.25s;cursor:pointer;position:relative;overflow:hidden}.drop:hover,.drop.drag{border-color:#22d3ee;background:rgba(34,211,238,.10);transform:translateY(-2px)}
    .drop:before{content:"";position:absolute;inset:-80px;background:conic-gradient(from 90deg,transparent,#22d3ee22,transparent,#8b5cf622,transparent);animation:spin 7s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}.dropInner{position:relative;z-index:1}.icon{font-size:70px;margin-bottom:12px;animation:pulse 1.7s ease-in-out infinite}@keyframes pulse{50%{transform:scale(1.08)}}
    input[type=file]{display:none}.btns{display:flex;flex-wrap:wrap;gap:12px;margin-top:18px}.btn{border:0;border-radius:16px;padding:13px 18px;font-weight:800;cursor:pointer;color:white;background:linear-gradient(135deg,#0ea5e9,#7c3aed);box-shadow:0 13px 28px rgba(14,165,233,.26);transition:.2s;text-decoration:none;display:inline-flex;align-items:center;gap:8px}.btn:hover{transform:translateY(-2px)}.btn.secondary{background:rgba(255,255,255,.09);box-shadow:none;border:1px solid rgba(255,255,255,.13)}.btn.good{background:linear-gradient(135deg,#10b981,#14b8a6)}
    .method{margin-top:18px;display:flex;gap:10px;flex-wrap:wrap}.method label{padding:10px 14px;border-radius:14px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.11);cursor:pointer;color:#cbd5e1}.method input{accent-color:#22d3ee}.small{font-size:13px;color:#93a7bd;margin-top:10px;line-height:1.5}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:16px}.mini{background:rgba(15,23,42,.55);border:1px solid rgba(255,255,255,.11);padding:14px;border-radius:18px}.mini b{display:block;font-size:22px;color:#67e8f9}.mini span{font-size:12px;color:#9fb2c7}
    .imageBox{min-height:385px;border-radius:24px;background:linear-gradient(45deg,#1e293b 25%,transparent 25%),linear-gradient(-45deg,#1e293b 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#1e293b 75%),linear-gradient(-45deg,transparent 75%,#1e293b 75%);background-size:24px 24px;background-position:0 0,0 12px,12px -12px,-12px 0;display:grid;place-items:center;overflow:hidden;border:1px solid rgba(255,255,255,.12);position:relative}.imageBox img{max-width:100%;max-height:385px;object-fit:contain}.empty{color:#9fb2c7;text-align:center;padding:20px}.loader{display:none;align-items:center;gap:12px;color:#cffafe}.ring{width:30px;height:30px;border-radius:50%;border:4px solid rgba(255,255,255,.18);border-top-color:#22d3ee;animation:spin .8s linear infinite}.status{margin-top:14px;min-height:24px;color:#bae6fd}.history{margin-top:22px;padding:22px}.historyHead{display:flex;justify-content:space-between;align-items:center;gap:15px;margin-bottom:14px}.tableWrap{overflow:auto}table{width:100%;border-collapse:collapse;min-width:760px}th,td{text-align:left;padding:12px 10px;border-bottom:1px solid rgba(255,255,255,.1)}th{color:#67e8f9;font-size:13px}td{color:#dbeafe;font-size:14px}.tag{padding:6px 9px;border-radius:999px;background:rgba(34,211,238,.12);color:#a5f3fc}.footer{margin-top:18px;color:#8fa4bd;text-align:center;font-size:13px}.toast{position:fixed;right:20px;top:20px;z-index:10;background:#0f172a;border:1px solid rgba(255,255,255,.14);padding:13px 16px;border-radius:15px;box-shadow:0 20px 60px rgba(0,0,0,.35);display:none}.toast.show{display:block;animation:down .3s ease both}
    @media(max-width:900px){.hero{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column}.pill{white-space:normal}.grid2{grid-template-columns:1fr}}
  </style>
</head>
<body>
  <div class="glow g1"></div><div class="glow g2"></div><div class="glow g3"></div><div id="toast" class="toast"></div>
  <div class="wrap">
    <header>
      <div class="brand"><div class="logo">✂️</div><div><h1>Background Removal Pro</h1><p class="sub">Upload image, remove background, preview transparent PNG and download result. Built with Python, Flask, OpenCV, NumPy, SQLite, HTML, CSS and JavaScript.</p></div></div>
      <div class="pill">VS Code Easy Project • One app.py</div>
    </header>
    <section class="hero">
      <div class="card upload">
        <form id="form">
          <label class="drop" id="drop">
            <input id="file" name="image" type="file" accept="image/*" />
            <div class="dropInner"><div class="icon">🖼️</div><h2>Drop image here</h2><p class="small">or click to choose PNG / JPG / WEBP / BMP</p><p id="fileName" class="small">No file selected</p></div>
          </label>
          <div class="method"><label><input type="radio" name="method" value="grabcut" checked> Smart GrabCut</label><label><input type="radio" name="method" value="greenscreen"> Green/Blue Screen</label></div>
          <div class="btns"><button class="btn" type="submit">🚀 Remove Background</button><button type="button" class="btn secondary" id="clearBtn">🧹 Clear</button><a class="btn secondary" href="/report.png" target="_blank">📊 Report</a></div>
        </form>
        <div class="grid2"><div class="mini"><b id="totalCount">{{ stats.total }}</b><span>Total processed</span></div><div class="mini"><b id="avgMs">{{ stats.avg_ms }}</b><span>Average ms</span></div></div>
        <p class="small">Note: Matplotlib import is safe now. If your PC has Matplotlib error, app will still run and use OpenCV chart fallback.</p>
      </div>
      <div class="card preview">
        <div class="imageBox" id="imageBox"><div class="empty">Result preview will appear here<br>Transparent PNG output supported</div></div>
        <div class="loader" id="loader"><div class="ring"></div><b>Processing image...</b></div>
        <div class="status" id="status"></div>
        <div class="btns"><a class="btn good" id="downloadBtn" style="display:none" download>⬇️ Download PNG</a><button class="btn secondary" id="copyBtn" style="display:none">🔗 Copy link</button></div>
      </div>
    </section>
    <section class="card history">
      <div class="historyHead"><h2>Recent History</h2><button class="btn secondary" id="refreshBtn">🔄 Refresh</button></div>
      <div class="tableWrap"><table><thead><tr><th>ID</th><th>File</th><th>Size</th><th>Foreground</th><th>Time</th><th>Method</th><th>Date</th></tr></thead><tbody id="historyBody"></tbody></table></div>
    </section>
    <p class="footer">Created for diploma project demo. Single code file: app.py</p>
  </div>
<script>
const form=document.getElementById('form'),file=document.getElementById('file'),drop=document.getElementById('drop'),fileName=document.getElementById('fileName'),imageBox=document.getElementById('imageBox'),loader=document.getElementById('loader'),statusEl=document.getElementById('status'),downloadBtn=document.getElementById('downloadBtn'),copyBtn=document.getElementById('copyBtn'),toast=document.getElementById('toast');
function showToast(msg){toast.textContent=msg;toast.classList.add('show');setTimeout(()=>toast.classList.remove('show'),2500)}
function setLoading(v){loader.style.display=v?'flex':'none';statusEl.textContent=v?'Please wait, OpenCV is removing background...':''}
function selectedMethod(){return document.querySelector('input[name="method"]:checked').value}
file.addEventListener('change',()=>{fileName.textContent=file.files[0]?file.files[0].name:'No file selected'});
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add('drag')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove('drag')}));
drop.addEventListener('drop',e=>{if(e.dataTransfer.files.length){file.files=e.dataTransfer.files;fileName.textContent=file.files[0].name}});
form.addEventListener('submit',async e=>{e.preventDefault();if(!file.files[0]){showToast('Please select image first');return}const data=new FormData();data.append('image',file.files[0]);data.append('method',selectedMethod());setLoading(true);downloadBtn.style.display='none';copyBtn.style.display='none';try{const res=await fetch('/remove',{method:'POST',body:data});const out=await res.json();if(!out.ok)throw new Error(out.error||'Processing failed');imageBox.innerHTML=`<img alt="Result" src="data:image/png;base64,${out.preview}">`;downloadBtn.href=out.download_url;downloadBtn.style.display='inline-flex';copyBtn.style.display='inline-flex';copyBtn.dataset.link=location.origin+out.download_url;statusEl.innerHTML=`✅ Done in <b>${out.processing_ms} ms</b> • Foreground pixels: <b>${out.foreground_pixels}</b>`;document.getElementById('totalCount').textContent=out.stats.total;document.getElementById('avgMs').textContent=out.stats.avg_ms;loadHistory();showToast('Background removed successfully')}catch(err){statusEl.textContent='❌ '+err.message;showToast(err.message)}finally{setLoading(false)}});
document.getElementById('clearBtn').onclick=()=>{file.value='';fileName.textContent='No file selected';imageBox.innerHTML='<div class="empty">Result preview will appear here<br>Transparent PNG output supported</div>';downloadBtn.style.display='none';copyBtn.style.display='none';statusEl.textContent=''};
copyBtn.onclick=async()=>{await navigator.clipboard.writeText(copyBtn.dataset.link||'');showToast('Download link copied')};
document.getElementById('refreshBtn').onclick=loadHistory;
async function loadHistory(){const res=await fetch('/history');const data=await res.json();const body=document.getElementById('historyBody');body.innerHTML='';if(!data.rows.length){body.innerHTML='<tr><td colspan="7">No history yet</td></tr>';return}for(const r of data.rows){const tr=document.createElement('tr');tr.innerHTML=`<td>${r.id}</td><td>${r.original_name}</td><td>${r.width}×${r.height}</td><td>${r.foreground_pixels}</td><td>${r.processing_ms} ms</td><td><span class="tag">${r.method}</span></td><td>${r.created_at}</td>`;body.appendChild(tr)}}
loadHistory();
</script>
</body>
</html>
'''

# -----------------------------------------------------------------------------
# Flask routes
# -----------------------------------------------------------------------------

@app.route("/")
def home():
    return render_template_string(HTML_PAGE, stats=stats_summary())


@app.route("/remove", methods=["POST"])
def remove_route():
    start = time.time()
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No image uploaded."}), 400
    f = request.files["image"]
    if not allowed_file(f.filename):
        return jsonify({"ok": False, "error": "Unsupported file type."}), 400
    method = request.form.get("method", "grabcut")
    try:
        image = read_image_from_upload(f)
        base = safe_name(Path(f.filename).stem)
        if method == "greenscreen":
            rgba, alpha = remove_background_green_screen(image)
        else:
            rgba, alpha = remove_background_grabcut(image)
            method = "grabcut"
        output_name, output_path = save_rgba_png(rgba, base)
        preview = make_checkerboard_preview(rgba)
        preview64 = encode_png_array(preview)
        h, w = rgba.shape[:2]
        fg = int(np.count_nonzero(alpha > 10))
        bg = int(alpha.size - fg)
        processing_ms = int((time.time() - start) * 1000)
        row = {
            "original_name": safe_name(f.filename),
            "output_name": output_name,
            "width": w,
            "height": h,
            "foreground_pixels": fg,
            "background_pixels": bg,
            "processing_ms": processing_ms,
            "method": method,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        row_id = insert_history(row)
        return jsonify({
            "ok": True,
            "id": row_id,
            "preview": preview64,
            "download_url": url_for("download_file", name=output_name),
            "foreground_pixels": fg,
            "background_pixels": bg,
            "processing_ms": processing_ms,
            "stats": stats_summary(),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/download/<name>")
def download_file(name):
    clean = safe_name(name)
    path = OUTPUT_DIR / clean
    if not path.exists():
        return "File not found", 404
    return send_file(path, mimetype="image/png", as_attachment=True, download_name=clean)


@app.route("/history")
def history_route():
    rows = read_history(20)
    return jsonify({"ok": True, "rows": rows, "stats": stats_summary()})


@app.route("/report.png")
def report_png():
    img_io, engine = chart_with_matplotlib_or_cv()
    return send_file(img_io, mimetype="image/png", download_name=f"report_{engine}.png")


@app.route("/api/stats")
def api_stats():
    df_or_rows = history_dataframe_safe()
    summary = stats_summary()
    if hasattr(df_or_rows, "to_dict"):
        summary["pandas"] = "available"
        try:
            summary["max_ms"] = int(df_or_rows["processing_ms"].max()) if len(df_or_rows) else 0
        except Exception:
            summary["max_ms"] = 0
    else:
        summary["pandas"] = "fallback-list"
        summary["max_ms"] = max([r.get("processing_ms", 0) for r in df_or_rows], default=0)
    return jsonify(summary)

# -----------------------------------------------------------------------------
# Optional Tkinter desktop launcher
# -----------------------------------------------------------------------------

def run_server_thread():
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)


def open_browser_later():
    time.sleep(1.2)
    webbrowser.open("http://127.0.0.1:5000")


def start_desktop():
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
    except Exception as exc:
        print("Tkinter not available:", exc)
        run_server_thread()
        return
    server = threading.Thread(target=run_server_thread, daemon=True)
    server.start()
    browser = threading.Thread(target=open_browser_later, daemon=True)
    browser.start()
    root = tk.Tk()
    root.title(APP_NAME)
    root.geometry("430x260")
    root.resizable(False, False)
    title = ttk.Label(root, text="Background Removal Pro", font=("Segoe UI", 18, "bold"))
    title.pack(pady=(28, 8))
    text = ttk.Label(root, text="Flask web app is running on:\nhttp://127.0.0.1:5000", justify="center")
    text.pack(pady=8)
    def open_now():
        webbrowser.open("http://127.0.0.1:5000")
    ttk.Button(root, text="Open Browser", command=open_now).pack(pady=12)
    ttk.Label(root, text="Close this window to stop desktop launcher.", foreground="#555").pack(pady=8)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def print_help():
    print("\nBackground Removal Pro")
    print("Run web app:     python app.py")
    print("Run desktop UI:  python app.py --desktop")
    print("Open browser:    http://127.0.0.1:5000\n")


if __name__ == "__main__":
    init_db()
    if "--help" in sys.argv:
        print_help()
    elif "--desktop" in sys.argv:
        start_desktop()
    else:
        print_help()
        app.run(host="127.0.0.1", port=5000, debug=True)
