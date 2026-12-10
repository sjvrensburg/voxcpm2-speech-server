#!/usr/bin/env python3
"""VoxCPM2 speech proxy: saved voices, long text and clean audio in front of llama-server.

llama-server (llama-voxcpm2.service, :8114) runs the model. This proxy (:8115) adds what it
lacks, each measured on 2026-12-10 (README.md, "Findings"):

- Saved voices. A voice is a 16 kHz reference clip in VOICES_DIR, sent with every request, so
  every paragraph clones the same speaker. A voice described in words alone is re-invented on
  each request and drifts between paragraphs.
- 16 kHz references. llama.cpp resamples the reference with a linear resampler that aliases a
  44.1/48 kHz clip, and the clone then hisses ("tsst") at word ends. `lock` resamples with soxr.
- Long text. Paragraphs (and long ones at sentence ends) are rendered one at a time, a runaway
  take (too long for its words) is re-seeded, and the parts are joined with pauses.
- Post processing, per part: the Inworld voice isolator (a steady ~197 Hz tone under the
  speech and in the pauses, measured up to -37 dBFS), a treble shelf and low-pass (the model's
  bright sibilant bursts up to 20 kHz), a warmth EQ (the isolated voice sounds slightly thin),
  then a gain to -18 LUFS so parts match. Without the isolator installed, "classic" is used:
  the same treble filters and a gentle gate, which cannot remove the tone under speech.
- Formats: mp3 (default, as OpenAI), wav, flac, opus, aac, pcm. `speed` via atempo.
- On demand: the backend is started when a request needs it and stopped after IDLE_STOP_S idle
  seconds, but only if this proxy started it.

Usage:
  voxcpm2-proxy.py serve
  voxcpm2-proxy.py lock NAME SOURCE.wav [--description TEXT]
  voxcpm2-proxy.py design --description TEXT [--text TEXT] [--seeds 1-6] --out DIR

Standard library only, plus ffmpeg on PATH. The isolator runs as a separate program
(VOXCPM2_ISOLATOR, from the inworld-voice-isolation package in its own venv); this proxy only
calls it.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND = os.environ.get("VOXCPM2_BACKEND", "http://127.0.0.1:8114")
BACKEND_UNIT = os.environ.get("VOXCPM2_BACKEND_UNIT", "llama-voxcpm2.service")
HOST = os.environ.get("VOXCPM2_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOXCPM2_PORT", "8115"))
VOICES_DIR = Path(os.environ.get("VOXCPM2_VOICES", Path.home() / ".local/share/voxcpm2/voices"))
DEFAULT_VOICE = os.environ.get("VOXCPM2_DEFAULT_VOICE", "analyst")
IDLE_STOP_S = int(os.environ.get("VOXCPM2_IDLE_STOP_S", "900"))
ISOLATOR = os.environ.get("VOXCPM2_ISOLATOR",
                          str(Path.home() / ".local/lib/voxcpm2/isolator/bin/voice-isolate"))
ISOLATOR_THREADS = os.environ.get("VOXCPM2_ISOLATOR_THREADS", "16")

SAMPLE_RATE = 48000
TARGET_LUFS = -18.0
MAX_CHARS = 600            # a part longer than this is split at sentence ends
PAUSE_PARAGRAPH_S = 0.6
PAUSE_SENTENCE_S = 0.25
MAX_INPUT_CHARS = 20000
RETRIES = 3
# Seconds of audio per word. Narration measured 0.29-0.36; the model's runaway case (no stop
# until 6 frames per text token) is several times that. Outside the band, re-seed.
SEC_PER_WORD = (0.12, 0.8)

# Chosen by ear on 2026-12-10 (seed-6 "analyst" voice). Each preset: (isolate first?, filter).
# "default" was preferred over "classic" and over notch filters or DPDFNet, which left the voice
# tinny. "none" sends the model's audio as is (still levelled).
TREBLE = "highshelf=f=6500:g=-7:t=s:w=0.7,lowpass=f=11000:poles=2"
WARMTH = "equalizer=f=230:t=o:w=1.5:g=2.5,equalizer=f=3200:t=o:w=1.2:g=-1.5"
GATE = "agate=threshold=0.004:ratio=4:range=0.05:attack=3:release=150:knee=2"
POST_FILTERS = {
    "default": (True, f"{TREBLE},{WARMTH}"),
    "classic": (False, f"{TREBLE},{GATE}"),
    "none": (False, "anull"),
}

ENCODERS = {
    "mp3": (["-c:a", "libmp3lame", "-b:a", "160k", "-f", "mp3"], "audio/mpeg"),
    "wav": (["-c:a", "pcm_s16le", "-f", "wav"], "audio/wav"),
    "flac": (["-c:a", "flac", "-f", "flac"], "audio/flac"),
    "opus": (["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"], "audio/ogg"),
    "aac": (["-c:a", "aac", "-b:a", "160k", "-f", "adts"], "audio/aac"),
    "pcm": (["-c:a", "pcm_s16le", "-f", "s16le"], f"audio/L16; rate={SAMPLE_RATE}; channels=1"),
}

synth_lock = threading.Lock()   # the backend runs one slot; parts are rendered in turn
state = {"started_by_us": False, "last_used": time.time(), "busy": 0}
state_lock = threading.Lock()


def log(msg):
    print(msg, file=sys.stderr, flush=True)


class BadRequest(Exception):
    pass


# --- backend ---------------------------------------------------------------------------------

def backend_up():
    try:
        with urllib.request.urlopen(f"{BACKEND}/health", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def ensure_backend():
    if backend_up():
        return
    log(f"starting {BACKEND_UNIT}")
    subprocess.run(["systemctl", "--user", "start", BACKEND_UNIT], check=True)
    with state_lock:
        state["started_by_us"] = True
    for _ in range(120):
        if backend_up():
            return
        time.sleep(0.5)
    raise RuntimeError(f"{BACKEND_UNIT} did not become healthy within 60 s")


def idle_reaper():
    while True:
        time.sleep(30)
        with state_lock:
            idle = time.time() - state["last_used"]
            stop = state["started_by_us"] and state["busy"] == 0 and idle > IDLE_STOP_S
            if stop:
                state["started_by_us"] = False
        if stop:
            log(f"idle {idle:.0f} s, stopping {BACKEND_UNIT}")
            subprocess.run(["systemctl", "--user", "stop", BACKEND_UNIT])


def backend_tts(body, timeout=1800):
    req = urllib.request.Request(f"{BACKEND}/tts", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"backend {e.code}: {e.read()[:300].decode(errors='replace')}")


# --- voices ----------------------------------------------------------------------------------

def voice_names():
    return sorted(p.stem for p in VOICES_DIR.glob("*.wav"))


def load_voice(name):
    if isinstance(name, dict):
        name = name.get("id")
    name = name or DEFAULT_VOICE
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(name)):
        raise BadRequest(f"bad voice name {name!r}")
    wav = VOICES_DIR / f"{name}.wav"
    if not wav.is_file():
        raise BadRequest(f"unknown voice {name!r}; voices: {', '.join(voice_names()) or 'none'}")
    meta_path = VOICES_DIR / f"{name}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return name, base64.b64encode(wav.read_bytes()).decode(), meta


# --- text ------------------------------------------------------------------------------------

def split_text(text):
    """[(part, pause_after_s)]: paragraphs, long ones cut at sentence ends."""
    out = []
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    for para in filter(None, paras):
        sentences = re.split(r"(?<=[.!?…])\s+", para)
        chunk = ""
        for s in sentences:
            if chunk and len(chunk) + 1 + len(s) > MAX_CHARS:
                out.append((chunk, PAUSE_SENTENCE_S))
                chunk = s
            else:
                chunk = f"{chunk} {s}".strip()
        if chunk:
            out.append((chunk, PAUSE_PARAGRAPH_S))
    if out:
        out[-1] = (out[-1][0], 0.0)
    return out


# --- audio -----------------------------------------------------------------------------------

def ffmpeg(*args, capture=False):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='replace')[-400:]}")
    return r


def duration(wav):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "csv=p=0", str(wav)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def lufs(wav):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav), "-af", "ebur128",
                        "-f", "null", "-"], capture_output=True, text=True)
    found = re.findall(r"I:\s+(-?[0-9.]+) LUFS", r.stderr)
    return float(found[-1]) if found else None


def render_part(text, ref_b64, seed, extra, work, idx):
    """Render one part, re-seeding a runaway or truncated take. Returns (wav, seed, tries)."""
    words = max(1, len(text.split()))
    best = None
    for attempt in range(RETRIES + 1):
        s = seed + attempt
        body = {"input": text, "speaker_ref_b64": ref_b64, "seed": s, **extra}
        raw = work / f"part{idx:03d}-s{s}.wav"
        raw.write_bytes(backend_tts(body))
        rate = duration(raw) / words
        off = 0.0 if SEC_PER_WORD[0] <= rate <= SEC_PER_WORD[1] else abs(rate - 0.33)
        if best is None or off < best[0]:
            best = (off, raw, s)
        if off == 0.0:
            break
        log(f"part {idx}: {rate:.2f} s/word at seed {s}, re-seeding")
    return best[1], best[2], attempt


def isolator_available():
    return os.access(ISOLATOR, os.X_OK)


def isolate(raws, work):
    """Run the voice isolator over all parts in one call (one model load). Returns new paths."""
    src, dst = work / "iso-in", work / "iso-out"
    src.mkdir()
    for raw in raws:
        os.link(raw, src / raw.name)
    env = {**os.environ, "OMP_NUM_THREADS": ISOLATOR_THREADS}
    t0 = time.time()
    r = subprocess.run([ISOLATOR, str(src), str(dst), "--device", "cpu", "--no-background",
                        "--float32"], capture_output=True, env=env, stdin=subprocess.DEVNULL)
    out = [dst / raw.name for raw in raws]
    if r.returncode != 0 or not all(p.is_file() for p in out):
        raise RuntimeError(f"voice isolator failed: {r.stderr.decode(errors='replace')[-400:]}")
    log(f"isolated {len(raws)} parts in {time.time() - t0:.1f}s")
    return out


def post_process(raw, post, work, idx):
    filtered = work / f"part{idx:03d}-f.wav"
    ffmpeg("-i", str(raw), "-af", POST_FILTERS[post][1], "-ar", str(SAMPLE_RATE), "-ac", "1",
           str(filtered))
    level = lufs(filtered)
    if level is None or level < -70:
        return filtered
    out = work / f"part{idx:03d}-n.wav"
    ffmpeg("-i", str(filtered), "-af", f"volume={TARGET_LUFS - level:.2f}dB,alimiter=limit=0.89:level=false",
           "-ar", str(SAMPLE_RATE), str(out))
    return out


def join_and_encode(parts, fmt, speed, work):
    lst = work / "list.txt"
    lines = []
    for i, (wav, pause) in enumerate(parts):
        lines.append(f"file '{wav}'")
        if pause > 0:
            sil = work / f"sil{i:03d}.wav"
            ffmpeg("-f", "lavfi", "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono", "-t", f"{pause}",
                   "-c:a", "pcm_s16le", str(sil))
            lines.append(f"file '{sil}'")
    lst.write_text("\n".join(lines) + "\n")
    enc, ctype = ENCODERS[fmt]
    af = ["-af", f"atempo={speed}"] if speed != 1.0 else []
    out = work / f"out.{fmt}"
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), *af, "-ar", str(SAMPLE_RATE), "-ac", "1",
           *enc, str(out))
    return out.read_bytes(), ctype


def synthesize(req):
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise BadRequest("'input' must be a non-empty string")
    if len(text) > MAX_INPUT_CHARS:
        raise BadRequest(f"'input' is longer than {MAX_INPUT_CHARS} characters")
    fmt = req.get("response_format") or "mp3"
    if fmt not in ENCODERS:
        raise BadRequest(f"response_format must be one of {', '.join(ENCODERS)}")
    speed = float(req.get("speed", 1.0))
    if not 0.5 <= speed <= 2.0:
        raise BadRequest("speed must be between 0.5 and 2.0")
    name, ref_b64, meta = load_voice(req.get("voice"))
    post = req.get("post", meta.get("post", "default"))
    if post not in POST_FILTERS:
        raise BadRequest(f"post must be one of {', '.join(POST_FILTERS)}")
    if POST_FILTERS[post][0] and not isolator_available():
        log(f"no voice isolator at {ISOLATOR}; using post=classic")
        post = "classic"
    seed = int(req.get("seed", meta.get("seed", 1)))
    extra = {k: req[k] for k in ("flow_steps", "cfg_scale", "temperature") if k in req}

    parts = split_text(text)
    t0 = time.time()
    with state_lock:
        state["busy"] += 1
    try:
        with synth_lock, tempfile.TemporaryDirectory(prefix="voxcpm2-") as tmp:
            ensure_backend()
            work = Path(tmp)
            raws, retries = [], 0
            for i, (part, _) in enumerate(parts):
                raw, _, tries = render_part(part, ref_b64, seed, extra, work, i)
                retries += tries
                raws.append(raw)
            if POST_FILTERS[post][0]:
                raws = isolate(raws, work)
            done = [(post_process(raw, post, work, i), pause)
                    for i, (raw, (_, pause)) in enumerate(zip(raws, parts))]
            audio, ctype = join_and_encode(done, fmt, speed, work)
    finally:
        with state_lock:
            state["busy"] -= 1
            state["last_used"] = time.time()
    log(f"voice={name} parts={len(parts)} retries={retries} chars={len(text)} "
        f"post={post} took={time.time() - t0:.1f}s format={fmt}")
    return audio, ctype, {"X-Voice": name, "X-Parts": str(len(parts)), "X-Retries": str(retries),
                          "X-Post": post}


# --- HTTP ------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "voxcpm2-proxy"

    def log_message(self, fmt, *args):
        log(f"{self.address_string()} {fmt % args}")

    def send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send(200, {"status": "ok", "backend_up": backend_up(),
                            "isolator": isolator_available()})
        elif self.path == "/v1/models":
            self.send(200, {"object": "list", "data": [{"id": "voxcpm2", "object": "model",
                                                        "owned_by": "local"}]})
        elif self.path in ("/v1/audio/voices", "/v1/voices"):
            self.send(200, {"default": DEFAULT_VOICE, "voices": [
                {"id": n, **(json.loads((VOICES_DIR / f"{n}.json").read_text())
                             if (VOICES_DIR / f"{n}.json").is_file() else {})}
                for n in voice_names()]})
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/audio/speech", "/tts"):
            self.send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(req, dict):
                raise BadRequest("body must be a JSON object")
            audio, ctype, headers = synthesize(req)
            self.send(200, audio, ctype, headers)
        except (BadRequest, ValueError, json.JSONDecodeError) as e:
            self.send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 -- report, keep serving
            log(f"error: {e}")
            self.send(500, {"error": str(e)})


def serve():
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=idle_reaper, daemon=True).start()
    log(f"voxcpm2-proxy on http://{HOST}:{PORT}, backend {BACKEND}, voices {VOICES_DIR}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


# --- voice tools -----------------------------------------------------------------------------

def lock(name, source, description=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        sys.exit("voice name: letters, digits, _ and - only")
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    out = VOICES_DIR / f"{name}.wav"
    # soxr, not llama.cpp's linear resampler: see the module docstring. 30 s is the model's cap.
    ffmpeg("-i", str(source), "-t", "30", "-af", "aresample=resampler=soxr", "-ar", "16000",
           "-ac", "1", "-c:a", "pcm_s16le", str(out))
    meta = {"source": str(Path(source).resolve()), "locked": time.strftime("%Y-%m-%d")}
    if description:
        meta["description"] = description
    (VOICES_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{out} ({duration(out):.1f} s)")


DESIGN_TEXT = ("The results look convincing at first glance, but the evidence is thinner than it "
               "appears. Three of the five studies used the same small sample, and none of them "
               "controlled for the season. So the real question is not whether the effect exists, "
               "but whether we have measured it at all.")


def design(description, text, seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    ensure_backend()
    prompt = f"({description.strip().strip('()')}){text}"
    for s in seeds:
        path = out / f"candidate-seed{s}.wav"
        path.write_bytes(backend_tts({"input": prompt, "seed": s}))
        print(f"{path} ({duration(path):.1f} s)")
    print("Listen, then: voxcpm2-proxy.py lock NAME <candidate.wav> --description '...'")


def parse_seeds(spec):
    seeds = []
    for piece in spec.split(","):
        a, _, b = piece.partition("-")
        seeds += range(int(a), int(b or a) + 1)
    return seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    p = sub.add_parser("lock", help="save a reference clip as a named voice")
    p.add_argument("name")
    p.add_argument("source", type=Path)
    p.add_argument("--description")
    p = sub.add_parser("design", help="render candidates for a voice described in words")
    p.add_argument("--description", required=True)
    p.add_argument("--text", default=DESIGN_TEXT)
    p.add_argument("--seeds", default="1-6")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "serve":
        serve()
    elif a.cmd == "lock":
        lock(a.name, a.source, a.description)
    else:
        design(a.description, a.text, parse_seeds(a.seeds), a.out)


if __name__ == "__main__":
    main()
