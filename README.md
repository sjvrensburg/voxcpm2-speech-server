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
- **Clean audio.** Each part gets a post filter (treble shelf, low-pass and a gentle gate)
  and is levelled to −18 LUFS. The [findings](#findings) below explain each step.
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
- About 5 GB of RAM while the model is loaded.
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
| `post` | `default` | `none` returns the model's audio without filtering or gating (still levelled) |
| `flow_steps`, `cfg_scale`, `temperature` | model defaults (10, 2.0, 1.0) | passed to llama-server |

Response headers: `X-Voice`, `X-Parts`, `X-Retries`. Other routes: `GET /health`,
`GET /v1/models`, `GET /v1/audio/voices`. `model` and `instructions` are accepted and ignored.

The proxy reads these environment variables: `VOXCPM2_PORT` (8115), `VOXCPM2_HOST` (127.0.0.1),
`VOXCPM2_BACKEND` (`http://127.0.0.1:8114`), `VOXCPM2_BACKEND_UNIT` (`llama-voxcpm2.service`),
`VOXCPM2_VOICES`, `VOXCPM2_DEFAULT_VOICE` (`analyst`) and `VOXCPM2_IDLE_STOP_S` (900).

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
   −83…−92 dBFS without clipping words. Rendering short parts also helps.
5. **Loudness** differs between parts, so each part is levelled to −18 LUFS. The full output
   measured −18.4.
6. **Runaway takes.** llama.cpp has no bad-case retry, so a part outside 0.12–0.8 seconds per
   word is re-rendered with the next seed, up to three times.

### Limits

- llama.cpp's VoxCPM2 runtime is marked experimental. The GGUF card reports lower similarity
  for Chinese clones than the PyTorch original. Continuation cloning (a reference clip plus its
  transcript) is not supported yet.
- The proxy renders one request at a time, at about real-time speed. It is meant for narration
  and batch work, not live conversation.
- The filter settings were chosen by ear for the voices tried. Use `"post": "none"` to compare.

## Licence

MIT for this repository. VoxCPM2 is Apache-2.0 (OpenBMB). llama.cpp is MIT.
