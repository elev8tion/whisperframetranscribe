#!/usr/bin/env python3
import json
import os
import subprocess
import uuid
import threading
import zipfile
import whisper
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)

# ── Auto-shutdown on browser close ──────────────────────────────────
import time

_last_heartbeat = time.time()
_first_heartbeat_received = False
HEARTBEAT_TIMEOUT = 15  # seconds with no heartbeat before shutdown
STARTUP_GRACE = 120  # seconds to wait for first browser connection


def _shutdown_watcher():
    while True:
        time.sleep(5)
        elapsed = time.time() - _last_heartbeat
        # Before any browser connects, use a longer grace period
        timeout = HEARTBEAT_TIMEOUT if _first_heartbeat_received else STARTUP_GRACE
        if elapsed > timeout:
            # Check no active jobs are running
            active = any(j["status"] not in ("done", "error") for j in jobs.values())
            if not active:
                pid_file = os.path.expanduser(f"~/.app-launcher/whisper-transcriber/server.pid")
                port_file = os.path.expanduser(f"~/.app-launcher/whisper-transcriber/server.port")
                for f in (pid_file, port_file):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
                os._exit(0)


UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_EXT = {".mp4", ".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".aac", ".wma", ".mov", ".mkv"}
VIDEO_EXT = {".mp4", ".webm", ".mov", ".mkv"}

jobs = {}


def probe_file(filepath):
    """Use ffprobe to get duration."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_streams", "-show_format", filepath,
            ],
            capture_output=True, text=True,
        )
        info = json.loads(result.stdout)
        duration = float(info.get("format", {}).get("duration", 0))
        return duration
    except Exception:
        return 0


def extract_frames(filepath, duration, job_id, base, interval=1.0):
    """Extract frames at uniform intervals. Returns (frame_files, segments)."""
    frames_dir = os.path.join(OUTPUT_DIR, f"frames_{job_id}")
    os.makedirs(frames_dir, exist_ok=True)

    frame_files = []
    segments = []
    ts = 0.0
    i = 0
    while ts < duration:
        filename = f"frame_{i:03d}_{ts:.2f}s.jpg"
        out_path = os.path.join(frames_dir, filename)
        subprocess.run(
            [
                "ffmpeg", "-ss", str(ts), "-i", filepath,
                "-frames:v", "1", "-q:v", "2", "-y", out_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(out_path):
            frame_files.append(filename)
            end = min(ts + interval, duration)
            segments.append({"start": ts, "end": end, "text": "", "frame": filename})
        ts += interval
        i += 1

    if frame_files:
        zip_name = f"{base}_{job_id}_frames.zip"
        zip_path = os.path.join(OUTPUT_DIR, zip_name)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in frame_files:
                zf.write(os.path.join(frames_dir, fname), fname)

    return frame_files, segments


def do_transcribe(filepath, model_name, job_id, base):
    """Run Whisper transcription. Returns (full_text, language, segments)."""
    jobs[job_id]["status"] = "loading_model"
    model = whisper.load_model(model_name)
    jobs[job_id]["status"] = "transcribing"
    result = model.transcribe(filepath, verbose=False)

    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
        })

    full_text = result.get("text", "").strip()
    language = result.get("language", "unknown")

    # Save .txt
    txt_path = os.path.join(OUTPUT_DIR, f"{base}_{job_id}.txt")
    with open(txt_path, "w") as f:
        f.write(full_text)

    # Save .srt
    srt_path = os.path.join(OUTPUT_DIR, f"{base}_{job_id}.srt")
    with open(srt_path, "w") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{_fmt_ts(seg['start'])} --> {_fmt_ts(seg['end'])}\n")
            f.write(f"{seg['text']}\n\n")

    return full_text, language, segments, os.path.basename(txt_path), os.path.basename(srt_path)


# ── Mode: transcribe_only ──────────────────────────────────────────

def worker_transcribe_only(job_id, filepath, model_name):
    try:
        base = jobs[job_id].get("original_name", job_id)
        full_text, language, segments, txt_file, srt_file = do_transcribe(
            filepath, model_name, job_id, base,
        )
        jobs[job_id].update({
            "status": "done",
            "mode": "transcribe",
            "text": full_text,
            "segments": segments,
            "language": language,
            "txt_file": txt_file,
            "srt_file": srt_file,
            "frames": [],
            "frames_zip": None,
            "frames_dir": None,
        })
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


# ── Mode: frames_only ──────────────────────────────────────────────

def worker_frames_only(job_id, filepath, interval):
    try:
        base = jobs[job_id].get("original_name", job_id)
        jobs[job_id]["status"] = "probing"
        duration = probe_file(filepath)
        if duration <= 0:
            raise ValueError("Could not determine video duration")

        jobs[job_id]["status"] = "extracting_frames"
        frame_files, segments = extract_frames(filepath, duration, job_id, base, interval)

        jobs[job_id].update({
            "status": "done",
            "mode": "frames",
            "text": "",
            "segments": segments,
            "language": None,
            "txt_file": None,
            "srt_file": None,
            "frames": frame_files,
            "frames_zip": f"{base}_{job_id}_frames.zip" if frame_files else None,
            "frames_dir": f"frames_{job_id}" if frame_files else None,
        })
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


# ── Mode: both (transcribe + frames) ──────────────────────────────

def worker_both(job_id, filepath, model_name, interval):
    try:
        base = jobs[job_id].get("original_name", job_id)

        # Step 1: transcribe
        full_text, language, transcript_segments, txt_file, srt_file = do_transcribe(
            filepath, model_name, job_id, base,
        )

        # Step 2: extract frames at uniform intervals
        jobs[job_id]["status"] = "probing"
        duration = probe_file(filepath)
        if duration <= 0:
            # fallback: use last segment end time
            if transcript_segments:
                duration = transcript_segments[-1]["end"]
            else:
                duration = 0

        jobs[job_id]["status"] = "extracting_frames"
        frame_files, frame_segments = extract_frames(filepath, duration, job_id, base, interval)

        # Merge: attach transcript text to each frame segment
        for fseg in frame_segments:
            texts = []
            for tseg in transcript_segments:
                # if transcript segment overlaps this frame's time window
                if tseg["end"] > fseg["start"] and tseg["start"] < fseg["end"]:
                    texts.append(tseg["text"])
            fseg["text"] = " ".join(texts)

        jobs[job_id].update({
            "status": "done",
            "mode": "both",
            "text": full_text,
            "segments": frame_segments,
            "language": language,
            "txt_file": txt_file,
            "srt_file": srt_file,
            "frames": frame_files,
            "frames_zip": f"{base}_{job_id}_frames.zip" if frame_files else None,
            "frames_dir": f"frames_{job_id}" if frame_files else None,
        })
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


def _fmt_ts(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


@app.route("/heartbeat", methods=["POST"])
def heartbeat():
    global _last_heartbeat, _first_heartbeat_received
    _last_heartbeat = time.time()
    _first_heartbeat_received = True
    return jsonify({"ok": True})


@app.route("/")
def index():
    global _last_heartbeat, _first_heartbeat_received
    _last_heartbeat = time.time()
    _first_heartbeat_received = True
    return send_from_directory(os.path.dirname(__file__), "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file provided"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"Unsupported format: {ext}"}), 400

    mode = request.form.get("mode", "transcribe")
    if mode not in ("transcribe", "frames", "both"):
        mode = "transcribe"

    model_name = request.form.get("model", "base")
    if model_name not in ("tiny", "base", "small", "medium", "large"):
        model_name = "base"

    interval = 1.0
    try:
        interval = float(request.form.get("interval", "1.0"))
        if interval < 0.1:
            interval = 0.1
        if interval > 30.0:
            interval = 30.0
    except ValueError:
        pass

    job_id = uuid.uuid4().hex[:8]
    save_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")
    file.save(save_path)

    original_name = os.path.splitext(file.filename)[0]

    jobs[job_id] = {
        "status": "queued",
        "filename": file.filename,
        "original_name": original_name,
        "model": model_name,
        "mode": mode,
    }

    if mode == "transcribe":
        target = worker_transcribe_only
        args = (job_id, save_path, model_name)
    elif mode == "frames":
        target = worker_frames_only
        args = (job_id, save_path, interval)
    else:
        target = worker_both
        args = (job_id, save_path, model_name, interval)

    t = threading.Thread(target=target, args=args, daemon=True)
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/download/<filename>")
def download(filename):
    safe_name = os.path.basename(filename)
    return send_from_directory(OUTPUT_DIR, safe_name, as_attachment=True)


@app.route("/frame/<job_id>/<filename>")
def serve_frame(job_id, filename):
    safe_job = os.path.basename(job_id)
    safe_name = os.path.basename(filename)
    frames_dir = os.path.join(OUTPUT_DIR, f"frames_{safe_job}")
    return send_from_directory(frames_dir, safe_name)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"\n  Whisper Transcriber running at http://localhost:{port}\n")
    watcher = threading.Thread(target=_shutdown_watcher, daemon=True)
    watcher.start()
    app.run(host="127.0.0.1", port=port, debug=False)
