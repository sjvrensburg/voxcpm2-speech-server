# voxcpm2-speech-server

A small, dependency-free speech server for [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)
that needs **no NVIDIA GPU, no CUDA and no PyTorch**. Stock
[llama.cpp](https://github.com/ggml-org/llama.cpp) (b12621 or newer) runs the model on the CPU.
A single-file Python proxy (standard library plus `ffmpeg`) in front of it adds what
`llama-server` lacks for narration:

- **Saved voices.** Design a voice from a description once, pick a take by ear, lock it, and
  every request clones it, so the speaker stays the same from paragraph to paragraph.
- **Long text.** Input is rendered paragraph by paragraph (long paragraphs split at sentence
  ends) and joined with pauses. A runaway take is re-seeded.
- **Clean audio.** Each part goes through a voice isolator (removes a steady hum the model
  adds), then a treble shelf, a low-pass and a warmth EQ, and is levelled to −18 LUFS. The
  [findings](#findings) below explain each step.
- **An OpenAI-style API.** It serves `POST /v1/audio/speech` and returns mp3 (the default), wav,
  flac, opus, aac or pcm. `speed` runs from 0.5 to 2.0.
- **On demand.** The proxy is resident and tiny. It starts the model server when a request
  arrives and stops it after 15 minutes idle.

```
client ──► voxcpm2-proxy :8115 ──► llama-server (VoxCPM2, CPU) :8114
           voices, splitting,       /tts
           filters, encoding
```

## Requirements

- llama.cpp **b12621+** built with any backend; `llama-server` is the only binary used.
- The GGUF weights from
  [moonbox-dev/VoxCPM2-GGUF](https://huggingface.co/moonbox-dev/VoxCPM2-GGUF): a base model
  (`voxcpm2-Q8_0.gguf`, 1.57 GB) **and** `mmproj-voxcpm2-F16.gguf` (2.01 GB). You can also
  convert them yourself with llama.cpp's `convert_hf_to_gguf.py` (see its
  `docs/multimodal/tts.md`).
- Python 3.9+ and `ffmpeg`/`ffprobe` with libmp3lame, libopus and soxr.
- About 5 GB of RAM while the model is loaded, plus about 7.5 GB while the isolator runs.
- Optional but the default: the [Inworld voice isolator](https://github.com/inworld-ai/voice-isolator)
  (Apache-2.0, PyTorch on CPU, about 0.9 GB installed) in its own venv. Without it the proxy
  falls back to `post: classic` and logs that it did.
- systemd user units for the on-demand start. Without systemd, start `llama-server` yourself;
  the proxy uses a backend that is already up.

## Install

```bash
hf download moonbox-dev/VoxCPM2-GGUF voxcpm2-Q8_0.gguf mmproj-voxcpm2-F16.gguf \
  --local-dir ~/models/voxcpm2

install -Dm755 voxcpm2-proxy.py ~/.local/lib/voxcpm2/voxcpm2-proxy.py
cp systemd/*.service ~/.config/systemd/user/
$EDITOR ~/.config/systemd/user/llama-voxcpm2.service   # paths to llama-server and the GGUFs
systemctl --user daemon-reload
systemctl --user enable --now voxcpm2-proxy             # not llama-voxcpm2: the proxy starts it

# the voice isolator, in its own venv (CPU PyTorch); weights download on first use
uv venv -p 3.12 ~/.local/lib/voxcpm2/isolator
VIRTUAL_ENV=~/.local/lib/voxcpm2/isolator uv pip install inworld-voice-isolation \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
~/.local/lib/voxcpm2/isolator/bin/voice-isolate-doctor --full
```

## Make a voice

```bash
P=~/.local/lib/voxcpm2/voxcpm2-proxy.py
python3 $P design --out /tmp/cand --seeds 1-6 \
  --description "Mid-30s British woman, medium-low pitch, crisp articulation, calm, analytical"
# listen to /tmp/cand/candidate-seed*.wav, then save the one you like:
python3 $P lock analyst /tmp/cand/candidate-seed6.wav --description "..."
```

A described voice comes out differently on every seed. Some seeds sound older, some brighter,
some hiss, so render several and choose by ear. `lock` also accepts a real recording of
someone who has agreed to it. Only clone voices you have permission to use.

Voices are stored as `~/.local/share/voxcpm2/voices/NAME.wav` (16 kHz mono, at most 30 s) plus
`NAME.json` (metadata; optional keys `seed` and `post`).

## Use

```bash
curl -s localhost:8115/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "First paragraph.\n\nSecond paragraph.", "voice": "analyst"}' -o out.mp3
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8115/v1", api_key="unused")
client.audio.speech.create(model="voxcpm2", voice="analyst",
                           input="Hello there.").write_to_file("hello.mp3")
```

| Field | Default | Notes |
|---|---|---|
| `input` | required | up to 20,000 characters; blank lines separate paragraphs |
| `voice` | `VOXCPM2_DEFAULT_VOICE` | a locked voice name, or `{"id": name}` |
| `response_format` | `mp3` | `mp3`, `wav`, `flac`, `opus`, `aac`, `pcm` (48 kHz s16le mono) |
| `speed` | `1.0` | 0.5–2.0, applied with ffmpeg `atempo` |
| `seed` | `1` | the first seed of each part; a retry uses seed + 1, + 2, … |
| `post` | `default` | `default`: isolator, treble shelf, low-pass, warmth EQ. `classic`: treble shelf, low-pass, gate (no isolator). `none`: the model's audio as is (still levelled) |
| `flow_steps`, `cfg_scale`, `temperature` | model defaults (10, 2.0, 1.0) | passed to llama-server |

Response headers: `X-Voice`, `X-Parts`, `X-Retries`, `X-Post` (the preset used). Other routes: `GET /health`,
`GET /v1/models`, `GET /v1/audio/voices`. `model` and `instructions` are accepted and ignored.

The proxy reads these environment variables: `VOXCPM2_PORT` (8115), `VOXCPM2_HOST` (127.0.0.1),
`VOXCPM2_BACKEND` (`http://127.0.0.1:8114`), `VOXCPM2_BACKEND_UNIT` (`llama-voxcpm2.service`),
`VOXCPM2_VOICES`, `VOXCPM2_DEFAULT_VOICE` (`analyst`), `VOXCPM2_IDLE_STOP_S` (900),
`VOXCPM2_ISOLATOR` (`~/.local/lib/voxcpm2/isolator/bin/voice-isolate`) and
`VOXCPM2_ISOLATOR_THREADS` (16).

**There is no authentication.** Keep it on loopback, or put an authenticating reverse proxy in
front before exposing it.

## Findings

All measured on 2026-12-10 on an AMD Ryzen AI Max+ 395 (Radeon 8060S iGPU, 128 GB),
llama.cpp b12974, Q8_0, English. Whisper large-v3 transcripts were word-exact throughout.

### Speed

| Setting | RTF (seconds to render one second of audio) |
|---|---|
| Vulkan, everything offloaded to the iGPU | 1.13–1.29 |
| **CPU, 16 threads** | **0.97** |
| CPU, cloned voice / 5 flow steps | 1.17 / 0.92 |
| Through the proxy, 3 paragraphs, cold start included | 1.26 (41.2 s of audio in 52 s) |

On this APU the CPU beat the iGPU. On a discrete GPU, measure before copying the CPU flags.

### Why each proxy step exists

1. **A described voice drifts.** With only a description, the model invents a new speaker on
   every request, and a fixed seed does not hold it once the text changes. Locking one take as
   a reference clip and cloning it for every part gives a consistent voice.
2. **Clones hissed ("tsst") at word ends.** llama.cpp downsamples the reference clip to 16 kHz
   with miniaudio's linear resampler, which aliases a 44.1 or 48 kHz clip. Resampling it with
   soxr first cut the share of 6–16 kHz energy in the clone from **7.3% to 1.9%**. Changing CFG
   (1.0–3.0), flow steps (16), temperature or the reference's loudness did not help. `lock` does
   the resampling.
3. **Some voices have bright sibilant bursts** reaching 20 kHz, even without cloning. The
   default filter applies −7 dB from 6.5 kHz and a gentle low-pass at 11 kHz. An automatic
   de-esser barely touched them.
4. **A ~200 Hz buzz in the pauses**, which grows through a long take (−71 dBFS in the first
   second, −55 by 5 s, −45 by 13 s on one voice). The hiss masks it until the filter removes the
   hiss. A gentle gate (threshold ≈ −48 dBFS, at most −26 dB) took a pause from −57…−68 to
   −83…−92 dBFS without clipping words. Rendering short parts also helps. This turned out
   to be the smaller half of the problem; see 7.
5. **Loudness** differs between parts, so each part is levelled to −18 LUFS. The full output
   measured −18.4.
6. **Runaway takes.** llama.cpp has no bad-case retry, so a part outside 0.12–0.8 seconds per
   word is re-rendered with the next seed, up to three times.
7. **A steady ~197 Hz tone under the speech** (found 2026-12-10, in published voice-overs with
   the analyst voice, where it sounded like machinery). It is close to a pure sine (overtones
   ≈ 50 dB down), sits at 182–211 Hz, and reached −37 dBFS in one pause, above the gate's
   threshold; under words no gate can touch it. The narrator voice showed no such tone. Tone
   removed in two pauses, and by ear:

   | Method | Tone removed | By ear |
   |---|---|---|
   | 20 Hz-wide notch at 197 Hz (ffmpeg `bandreject` ×2) | 21–37 dB | slightly tinny: the notch is inside this voice's pitch range |
   | DPDFNet8 48 kHz (ONNX, attn-limit 24) | 1.5–24 dB | some tone left |
   | notch + DPDFNet | 36–46 dB | tinniest |
   | **Inworld voice isolator, offline** | **49–76 dB** | clean, a little thin |

   The isolator leaves the long-term spectrum within 0.2 dB of the input; the thinness is
   probably the voice without the drone that sat on its pitch. Running it on the model's raw
   output, then the treble filters and a warmth EQ (+2.5 dB at 230 Hz, −1.5 dB at 3.2 kHz),
   was preferred by ear and is now `default`. It replaces the gate.

### Limits

- llama.cpp's VoxCPM2 runtime is marked experimental. The GGUF card reports lower similarity
  for Chinese clones than the PyTorch original. Continuation cloning (a reference clip plus its
  transcript) is not supported yet.
- The proxy renders one request at a time. The model runs at about real time; the isolator
  adds roughly 3–5 seconds per second of audio on this CPU (100 s for 15.5 s of audio end to
  end, on a busy machine; not benchmarked on a quiet one). Use `"post": "classic"` when speed
  matters more than the hum. It is meant for narration and batch work, not live conversation.
- The filter settings were chosen by ear for the voices tried. Use `"post": "none"` to compare.

## Licence

MIT for this repository. VoxCPM2 is Apache-2.0 (OpenBMB). llama.cpp is MIT.
