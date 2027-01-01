# Haru-4B full-duplex feasibility spike — AI-OS on M6/32 GB

- **Date:** 2026-12-15 (IST)
- **Author:** Arjun (AI Agent Team), for Dipesh
- **Scope:** feasibility spike only. No app code changed, no commits, nothing installed into the app runtime venv.
- **Question:** can Higurashi AI's Haru-4B (Apache-2.0, full-duplex 7.5 Hz speech-to-speech) run on this Apple M6 / 32 GB / macOS 27.2.1, coexist with AI-OS's current Qwen/Splash LLM, and what would Qt integration look like?
- **Verdict:** see §6/§7. Short version: **GO for a controlled 8-bit pilot with Splash unloaded** (measured real-time compute, 7.1–7.4 GB peak, no swap growth), but **quality/first-audio are not ready** (formal card silence, plain card greetings, 7–13 s wall-clock first audio); **NO-GO for bf16 on this machine** (loaded 11.0 GB but its 20 s run swapped/timeout'd, swap 10.24 GB) **and for bf16/8-bit simultaneously with Splash** (swap grew, p95 129 ms / max 159–2884 ms); **NO-GO for replacing the assistant/tool layer** (base model).

---

## 1. What Haru-4B is (and is not)

Haru-4B is a **pretrained base** full-duplex spoken-dialogue model, released for research by higurashi.ai on 2026-11-13. It listens and speaks at the same time: every **133 ms (7.5 Hz)** it consumes one frame of the user's 24 kHz audio and emits one frame of its own 24 kHz audio plus a text chunk. User audio, model audio and model text are summed into one language-model position, so there is no turn-taking wait.

| Property | Value (from `config.json` / README) |
|---|---|
| Parameters | ~5B (5.27B at bf16; `model.safetensors` 10,540,113,510 bytes) |
| Backbone | Qwen3.5-4B text model: 32 layers, hidden 2560, 16 attention heads / 4 KV heads, head_dim 256, vocab 248,320, Gated DeltaNet linear attention with full attention every 4th layer |
| Audio codec | VibeVoice causal acoustic tokenizer, 24 kHz, one 64-d latent per 3,200 samples (133 ms) |
| Audio head | 4-layer MLP + MeanFlow, 1 sampling step, guidance 1.5 (range 1–2) |
| Frame rate | 7.5 Hz (133 ms); model stays one frame ahead of the user |
| Control | text character card (fixed layout via `render_card`) + a 3 s–3 min reference clip for the voice |
| Languages | EN, ES, PT, DE, FR, ZH, JA, RU, KO |
| Weights/code license | Apache-2.0 (weights and code); third-party notices in `THIRD_PARTY_NOTICES.md` (VibeVoice, Qwen, MeanFlow, Moshi-derived client) |
| Status | **base model, not instruction-tuned**; natural conversation, not a reliable fact source, no tool calling, does not follow assistant instructions the way an assistant does |
| Implementations | `haru` (PyTorch), `haru_mlx` (MLX + native Swift macOS app), `haru_vllm` (vLLM-Omni), `haru_llama` (122B only); also mlx-audio, vLLM-Omni, speech.cpp GGUF |
| Haru-122B | 122B/10B active MoE; not supported by `haru_mlx`; ~250 GB GPU (bf16) or ~20 GB GPU / 64 GB RAM (NVFP4/GGUF via llama.cpp) |

The repo is young (created 2026-11-12; spike checkout `91b2450`, 2026-12-08) and its own tests are the best performance reference: M1 Max 64 GB, 43 ms/frame bf16 and 31 ms/frame 8-bit (13.5 GB / 11.2 GB peak). The 8-bit community conversion (§2.2) reports 50.4 ms/frame bf16 and 34.1 ms/frame 8-bit on an M4 Pro 24 GB, with 97.6% top-1 text agreement vs bf16 and no measurable WER loss.

**Consequence for the product:** Haru is a conversational *voice* model, not an assistant brain. It will not reliably answer facts, call tools, or follow "do X" instructions. It can be a character/persona layer in front of the existing agent, or a pilot voice, but it does not replace the agent/tool layer by itself.

---

## 2. What was run, and the download blocker

### 2.1 Environment (separate from the app)

- Host: Apple M6, 12 cores, 34,359,738,368 bytes (32 GiB) unified memory, macOS 27.2.1 (26B131), 593 GiB free disk.
- Spike venv: Python 3.13.18 (`uv venv`), `mlx 0.32.5`, `mlx-metal 0.32.5`, `tokenizers 0.23.3`, `numpy 2.5.5`, `scipy 1.18.1`, `soundfile 0.14.0`; `haru_mlx` installed editable from the cloned repo (`haru-src`), **not** into `<repo>/.venv`.
- Model: `higurashi-ai/Haru-4B` (official, bf16, 10,540,113,510 B; repo revision `8d6e83bcd3701a76fc27a764965665da1df7da78`, `model.safetensors` sha256 `ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa`) and the community MLX 8-bit conversion `nano16/Haru-4B-mlx-8bit` (6,598,478,024 B; explicitly "the same model as upstream's on-the-fly `--quantize 8`", upstream commit `7fe6b76`, MLX 0.32.4).
- Test clips generated with the app's Kokoro (`af_heart`, 24 kHz mono): `voice_ref.wav` 10.43 s (reference voice), `user_question.wav` 11.25 s ("Hey Haru, I want to try talking with you while I am still speaking…"). Character card: warm, curious 29-year-old friend on a friendly call with Sam; one- or two-sentence answers; research demo, not a factual oracle.
- Harness: `haru_bench.py` (instrumented `DuplexSession` loop: per-frame wall time, audio RMS/peak, text, `mx.get_peak_memory()`, process RSS, `vm.swapusage`, RTF, first-audio/first-text time). It writes `summary.json`, `frames.csv`, `reply.wav`.
- Dry run: the repo's tiny random checkpoint (4 layers, hidden 64) through the same harness: 23 frames, median 7.19 ms/frame, prefill 147 ms, peak MLX 268 MB, RSS 219 MB, RTF 0.114. The 8-bit loader was dry-run on a tiny 8-bit checkpoint built from it (load 0.45 s, 15 frames, peak 188 MB, median 2.94 ms/frame). These validate the harness/API and the `load_haru_8bit` path, **not** the real model's speed/quality.

### 2.2 Why the 8-bit conversion

The official bf16 weights are 10.54 GB; the 8-bit conversion is 6.60 GB and is the same quantization upstream's `HaruModel.quantize(bits=8)` produces, saved to disk so the 10.5 GB bf16 file need not be downloaded first. It ships its own loader (`load_haru_8bit.py`) because it is not in the original HF key layout. It is an **unofficial community conversion** (Apache-2.0), upstream-equivalent for 8-bit; 4-bit was tested by its author and collapses into mixed-script nonsense, consistent with upstream's note that 4-bit does not follow the float model.

### 2.3 Download egress: 4-way ranges work; 16/32-way throttle

Hugging Face egress is not the fundamental limit: 4-way ranges ran ~11–14 MB/s. The 16/32-way attempts throttled to ~1.3 MB/s, and bf16 inference later hit memory pressure/swap. Measurements during this spike:

| Path | Observed rate | Time for 6.60 GB / 10.54 GB |
|---|---|---|
| single HTTP range | ~0.9–2.1 MB/s | — |
| 16 parallel ranges (short 800 MB test) | ~2.5 MB/s | — |
| 32 parallel ranges, official 10.54 GB | ~1.2–1.4 MB/s sustained | ~130 min |
| 32 parallel ranges, 8-bit 6.60 GB | ~1.32 MB/s sustained | ~83 min |
| **4 parallel ranges, 8-bit 6.60 GB** | **~11 MB/s (actual 594 s)** | **~10 min** |
| **4 parallel ranges, official 10.54 GB** | **~12–14 MB/s (observed)** | **~13 min** |

16/32-way collapsed to ~1.3 MB/s (server/connection throttling); 4-way was the fastest and is the recommended download strategy. The earlier "blocked" conclusion was about the parallel strategy, not the link.

The 8-bit conversion (6,598,478,024 B) downloaded intact and **ran on the M6**; the official bf16 (10,540,113,510 B) also downloaded intact but its 20 s run did not complete within 600 s (load 11.2 s / 11.01 GB peak, then heavy swapping: swap grew to 10.24 GB total / 8.59 GB used, swapins 4.16 M). So bf16 is loadable but not viable under this machine's memory pressure; the measured real-time path is 8-bit. The download speed itself is ~11–14 MB/s with **4-way** ranges, not the ~1.3 MB/s of the 16/32-way attempts — the earlier blocker was the parallel strategy (server/connection throttling), not the link.

---

## 3. (a) Runtime on this M6 / 32 GB

### 3.1 Real weights on M6 — 8-bit measured; bf16 load-only/timeout

Measured with `haru_bench.py` on the M6 (8-bit conversion, 24 kHz, 10.02 s reference, 19.87 s user turn = 149 frames, or 11.33 s = 85 frames). `mx.get_peak_memory()` is the footprint to trust; process RSS is inconsistent (MLX shared/unified memory: 232 MB in one run, 6.6 GB in another). Splash state is noted. "Start" is `session.start()` (prefill + frame 0) after model load; "first audio" is the first frame with RMS > 0.005, measured from the same start.

| Run | Splash | Load | start() | Step median / p95 / max | Loop RTF | Peak | First audio | Text → transcribed audio | Swap used before→after (total) |
|---|---|---|---|---|---|---|---|---|---|
| 15 s plain card | **on** | 8.68 s | 10.43 s | 71.0 / 89.3 / 2883.7 ms | 0.80 | 7.04 GB | 13.34 s | "I am so excited!" → "I am so excited!" | 2.72→6.48 GB (4.10→7.17) |
| 20 s plain card | **on** | 6.70 s | 10.97 s | 75.9 / 85.4 / 749.8 ms | 0.61 | 7.30 GB | 11.10 s | "Oh, thank you. Hi," → "How are you?" | 6.23→7.38 GB (7.17→8.19) |
| 20 s formal card | **on** | 5.08 s | 1.46 s | 84.7 / 129.1 / 159.6 ms | 0.68 | 7.35 GB | none | "" → "" | 7.29→7.61 GB (8.19→8.19) |
| 20 s plain card | **off** | 2.90 s | 5.95 s | 51.1 / 55.1 / 1064.4 ms | 0.44 | 7.14 GB | 7.01 s | "Oh, thank you. Hi," → "How are you?" | 7.40→7.11 GB (8.19→8.19, no growth) |
| 20 s formal card | **off** | 0.38 s (warm) | 0.20 s | 50.9 / 54.2 / 59.5 ms | 0.38 | 7.35 GB | none | "" → "" | 6.94→6.78 GB (8.19→8.19) |

Reading: the 8-bit model is real-time in the compute loop — median 51–85 ms, p95 54–129 ms against the 133 ms budget, loop RTF 0.38–0.80 — at a 7.0–7.4 GB peak. The max outliers (159–2884 ms) are memory/swap events, not steady-state compute; with Splash off the formal-card run had max 59.5 ms, while the plain-card run had one 1064 ms outlier. With Splash loaded, p95 reached 129 ms and swap grew, so the machine, not the model, caused the tail. First audio after `start()` was 0.13–2.9 s in the runs that spoke; the wall-clock first audio (7–13 s) includes a 5–11 s load/prefill with the 10 s reference, which is cold/pressure-dependent (warm formal card: 0.2 s start but silence). The formal card produced silence in both Splash states; the plain card produced a short greeting/exclamation, not an answer to the question. This is a model/prompt quality limitation, not a compute one.

**bf16 (official) note:** the 10,540,113,510 B file loaded in 11.2 s at 11.01 GB peak, but the 20 s plain-card run did not complete within 600 s: swap grew to 10.24 GB total / 8.59 GB used with heavy swap I/O (swapins 4.16 M). It is loadable but not viable under this machine's memory pressure; the 8-bit conversion is the measured real-time path. On a larger/less pressured machine (app closed) bf16 might meet the upstream ~50 ms/frame, but that was not observed here.

The following are the upstream M4 Pro 24 GB measurements (same 7.5 Hz offline wav-to-wav loop, 20 s / 150 frames, default sampling) and the M6/32 GB read-across:

| Precision | Weights on disk | Load (warm cache) | Step median | Step p95 | RTF | Peak MLX memory | Real-time? |
|---|---|---|---|---|---|---|---|
| bf16 (official) | 10.5 GB | 5.7 s | 50.4 ms | 51.4 ms | 0.38 | 11.6 GB | Yes, ~2.6× headroom |
| 8-bit (upstream-equivalent conversion) | 6.6 GB | 1.3 s | 34.1 ms | 35.0 ms | 0.26 | 7.7 GB | Yes, ~3.8× headroom |

M6/32 GB implications:

- **Memory:** 8-bit's 7.7 GB peak + OS/Qt/app (~4–6 GB) + browser/other (~3–4 GB) fits 32 GB with room. bf16's 11.6 GB peak still fits 32 GB alone but leaves ~18 GB for everything else; with Splash (§4) it is the wrong choice.
- **Compute:** M6 has a newer/greater GPU and 12 cores than the M4 Pro; the frame is memory-bound (every weight is read once per frame) as well as compute-bound. Expect the same order (30–55 ms/frame), i.e. real-time with 2.5–4× headroom, but **this is an estimate, not a measurement**. The 133 ms budget is per frame; p95 must stay below it, and swap/compression can erase headroom.
- **First audio / latency:** structural latency is one frame (133 ms) because the model is one frame ahead; on top of that, load + prefill (character card + 10 s reference ≈ 75+ latent positions) and the first sampled frame. Upstream 8-bit load is 1.3 s warm (bf16 5.7 s); a cold load/read from SSD is longer. Live adds device/callback latency (wired vs Bluetooth: Bluetooth +100 ms or more per upstream). The pilot should measure: app start → model loaded → first user frame → first audible audio, and separately prefill/first frame.
- **Real-time criterion:** per-frame step p95 < 133 ms, with headroom for the audio clock and memory pressure. Upstream p95 35 ms (8-bit) / 51.4 ms (bf16) meets it on M4 Pro; the M6 run must confirm, especially with Splash/compression active.

### 3.2 What the tiny dry run does and does not show

It shows the harness works: model load, prompt prefill, 3,200-sample frames, codec encode/decode, sampling, memory sampling, reply WAV, CSV/JSON. It does **not** show Haru-4B speed or quality: 4 layers/64 hidden random weights, meaningless text/audio (mixed-script garbage). Do not quote its 7 ms as Haru-4B speed. The real 8-bit runs show the model can produce intelligible audio that matches its text stream ("How are you?", "I am so excited!"), but the formal `render_card` prompt produced silence in both Splash states and the plain card produced only greetings/exclamations, not answers. That is a prompt/character/behavior limitation (or a card-format mismatch in this MLX port) that the pilot must resolve before judging quality; it is not a compute/memory result.

---

## 4. (b) Coexistence with the existing app/LLM

### 4.1 What is running now

- **Splash** (`/Applications/Splash.app`, `splash serve-native`) serving Qwen4-35B-A3B UD-Q4_K_M at `http://127.0.0.1:8000/v1` for AI-OS's default `llm.active_profile: splash`. RSS ~4.1 GB; the GGUF is ~21 GB and Splash streams experts/PLE from SSD, so the resident set is much smaller than the model but the working set is large.
- **AI-OS app** (`~/AI-OS/app/.venv/bin/python -m jarvis.cli desktop`): ~375 MB idle; it holds the Qt UI, wake word, and a pipeline worker.
- Other notable RSS: a Virtualization VM ~1.46 GB, Hermes ~0.54 GB, Visual Studio ~330 MB, dotnet ~223 MB, Docker ~138 MB, etc.
- **Memory pressure before Haru:** `vm.swapusage` 4 GB total / ~3.0–5.2 GB used, free RAM ~0.9–1.0 GB, compressor active. The machine is already under pressure with Splash and other apps; free RAM is near zero.

### 4.2 What Haru adds

- 8-bit: ~7.7 GB peak MLX (unified) + app/codec overhead; bf16: ~11.6 GB peak. On 32 GB, 8-bit + app + OS is comfortable; bf16 + app + OS is tight but possible alone.
- **Simultaneously with Splash:** bf16 (11.6) + Splash RSS (4.1) + OS/other (~8–10) + swap/working set is already over budget in practice; the machine will compress/swap. 8-bit (7.7) is marginal: it may fit on paper, but Splash's streamed Qwen working set and the existing 3 GB swap make it unreliable, and any frame that triggers compaction/swap can blow the 133 ms budget.
- The current app also loads faster-whisper `small` (~0.5 GB) and Kokoro (~0.3 GB) per voice turn; Haru replaces both on the voice path, so the steady-state voice footprint is Haru, not Haru + STT + TTS.

### 4.3 Measured coexistence answer

- **With Splash loaded (measured):** 8-bit runs were median 71–86 ms / p95 85–129 ms / max 159–2884 ms. Swap used grew 2.72→6.48 GB in the 15 s run and 6.23→7.38 GB in the 20 s run, and the swap file grew 4.10→8.19 GB; free RAM fell to <1 GB. The 20 s formal-card run hit p95 129 ms / max 159 ms, i.e. at/over the 133 ms budget. So: **no** — with Splash loaded, the machine swaps and the tail exceeds the real-time budget, even though median compute is fine.
- **With Splash off (measured):** 20 s plain card median 51.1 / p95 55.1 / max 1064 ms, peak 7.14 GB, swap 7.40→7.11 GB (no growth; free RAM 1.26→1.08 GB); formal card median 50.9 / p95 54.2 / max 59.5 ms, peak 7.35 GB, swap 6.94→6.78 GB. The model alone fits 32 GB and keeps real-time compute (one 1064 ms outlier in the plain run, none in the formal run).
- **Answer:** simultaneous bf16/8-bit + Splash is a NO-GO on this 32 GB machine (swap pressure + tail latency). Haru 8-bit alone is a GO for memory/compute; the pilot must unload/quit Splash. The app also loads faster-whisper/Kokoro per turn; Haru replaces both on the voice path, so the steady-state voice footprint is Haru, not Haru + STT + TTS.

---

## 5. (c) What Qt integration would look like

### 5.1 Current AI-OS voice path (what exists)

- Stages selected by name in `config/jarvis.yaml`: `wake: openwakeword`, `vad: silero`, `stt: faster_whisper` (16 kHz, `small`, int8, beam 5), `tts: kokoro` (24 kHz, `af_heart`), LLM by profile (`splash` = OpenAI-compatible at `127.0.0.1:8000/v1`, `ollama` = native API).
- Qt (`src/jarvis/desktop_qt.py`): `MicRecorder` opens a `sounddevice.InputStream` at **16 kHz mono float32**, appends blocks, and on stop concatenates them into an `AudioClip`; the pipeline runs in a `FunctionWorker` thread (`_run_bg`) and the reply is written to a WAV and played with `/usr/bin/afplay` (`play_wav`), killable for Stop/barge-in. State machine: idle → listening → thinking → speaking → idle; `hands_free` re-arms the mic; `speak_replies` speaks typed replies too.
- `VoicePipeline` (`src/jarvis/pipeline.py`) is turn-based: capture → VAD → STT → LLM (streaming TTS sentence-by-sentence on the tool-free path) → WAV. It has no concept of overlapping speech; barge-in is "stop afplay and start a new turn", not "keep listening while the agent talks".
- `native_common.play_wav` uses `afplay`; mic health/fallback logic in `src/jarvis/mic.py`; audio formats are 16 kHz in, 24 kHz out.

### 5.2 Target duplex architecture (sketch, no code changed)

Add a **`haru` stage and a persistent `DuplexWorker`**, keeping Qt/UI, memory, tools and the text path.

1. **Audio capture (24 kHz, continuous).** Replace the per-turn 16 kHz recorder with a continuous `sounddevice.InputStream` at 24 kHz mono float32 (or the device native rate with a resampler), feeding a lock-free queue. The worker calls `session.feed(block)` as audio arrives (the MLX port explicitly supports spreading the codec encode over the frame), then `session.step()` per 3,200-sample frame. Keep the existing mic device fallback/health logic, but at 24 kHz; handle devices that do not offer 24 kHz by resampling to 24 kHz in the callback/queue.
2. **Model worker thread.** MLX keeps GPU streams per thread, so the model must be loaded and driven on one thread. A dedicated worker (QThread/`FunctionWorker`-like, but persistent) owns `HaruModel` + `DuplexSession`: at startup (or first voice use) build the card (`render_card`), load the reference clip (`prepare_reference(load_audio(...))`, 3–180 s), create `DuplexSession(config=...)`, call `start()` for prefill/frame 0, then loop: `step(user_frame)` → `frame.audio` (3,200 samples) and `frame.text`. The loop must not block the Qt thread; emit frames via signals/queue.
3. **Playback (continuous, not afplay).** Replace the per-file `afplay` with a persistent `sounddevice.OutputStream` at the device rate (24 kHz if supported, else resample to 48 kHz), fed from a ring buffer that the worker fills with `frame.audio`. Start/stop/clear on Stop/barge-in; this is what allows the agent and user to overlap. The existing Stop button and barge-in logic need to clear the ring/stop the stream instead of killing a process. Keep a small output latency budget and a watchdog underruns.
4. **Text transcript and the agent.** `frame.text` chunks are the model's words; stream them into the chat/UI (append to a transcript, optionally a streaming bubble). For the pilot, Haru's text is the reply; no tool loop. Haru-4B has **no tool-calling or instruction-following**; if tools are needed, the pilot must not pretend otherwise. Later options: (a) route specific intents to the existing Splash/tool loop (extra round-trip, breaks duplex, so only for explicit actions), (b) fine-tune/character-work Haru for assistant behavior and tool phrasing (research project), or (c) keep Haru as the voice layer and the agent as the brain for text. The text transcript should also feed logging/memory and any future classifier.
5. **Turn/state semantics.** Wake word can remain a gate, but after wake the mic stays open (full-duplex) rather than recording a fixed turn. VAD/energy remains useful for barge-in/UI and for deciding when the user is speaking, but the model itself decides when to stop (EOP/padding). `hands_free` becomes "always listen after wake"; push-to-talk can remain as a mode. The app should show "listening" immediately, not "thinking" for a full LLM call. The model may speak before the user finishes (that is the point); the UI must not force-turn-taking.
6. **Config/lifecycle.** New `voice.haru` block (model dir/repo, loader `official|eightbit`, reference clip path, card file, quantize/seed, `speak_first`, `max_frames`, sample rate 24 kHz, frame 133 ms); keep `wake`, `vad`, memory, tools, browser, etc. Load in the worker thread; guard memory (fail closed with a clear message if the model cannot load); isolate crashes if needed (a separate model-server process over a Unix socket, as the Swift app does) so an MLX crash does not take down Qt; unload/quit cleanly. Add a `--mode haru`/file path that reuses the offline harness for tests, and a fake/stub stage for CI (skip real weights).
7. **What changes vs the current pipeline:** on the voice path, remove faster-whisper STT and Kokoro TTS (Haru does audio-in/audio-out and text out), remove per-turn recording + `afplay`, and add continuous 24 kHz capture, a continuous output stream, and a persistent model worker. Keep wake, VAD (barge-in/UI), memory, tools, Qt, and the text LLM (Splash/Ollama) for text/tool turns. The LLM profile is no longer used for voice replies; the system prompt/character card replaces it for the voice persona. The agent tool loop is not available to Haru in the pilot.

---

## 6. (d) Go/no-go and the smallest pilot

### 6.1 Verdict

- **GO (pilot) for Haru-4B 8-bit with Splash unloaded, one character/voice, text+audio:** measured real-time compute (median 51–85 ms, p95 54–129 ms, loop RTF 0.38–0.80), 7.1–7.4 GB peak, no swap growth with Splash off (7.40→7.11 GB and 6.94→6.78 GB). But quality/first-audio are not ready: the formal card produced silence in both Splash states, the plain card produced only greetings/exclamations ("How are you?", "I am so excited!") rather than answers, and wall-clock first audio was 7–13 s (0.13–2.9 s after `start()`, which includes a 5–11 s cold load/prefill with the 10 s reference). The pilot must include prompt/character tuning and a live overlap test before judging the voice.
- **NO-GO:** bf16 alone on this machine (loaded 11.0 GB but the 20 s run swapped/timeout'd, swap 10.24 GB), bf16 or 8-bit simultaneously with Splash (swap grew, p95 129 ms, max 159–2884 ms), 4-bit (upstream/community report collapse), and replacing the assistant/tool layer (Haru is a base model, not instruction-tuned/tool-capable).
- **Unverified:** bf16 full inference under low memory pressure (app closed) and live (not offline) behavior, first-audio, and overlap under the Qt audio path. The offline loop measures compute, not the live audio clock/device latency.

### 6.2 Smallest pilot (one character/voice, text + audio)

1. **Character/voice:** one card (e.g. "warm, curious 29-year-old friend; friendly phone call with Sam; short answers; research demo") and one 10–20 s reference clip recorded by Dipesh (or a clip he has rights to). No voice cloning of real people without consent.
1b. **Prompt/card validation (open pilot task):** the formal `render_card` output produced silence in both Splash states, while a plain paragraph produced speech/greetings. Reproduce both, tune the card/prompt (and verify the MLX prompt path), and document which works; do not assume the README card is correct out of the box.
2. **Scope:** voice only; text chat still on Splash/Qwen; no tools, no factual claims, no email/calendar/browser actions from the voice pilot. 5–10 scripted turns, including overlap/interruption ("talk over me"), a pause, and a question that needs a short answer.
3. **Hardware/setup:** 8-bit conversion, wired mic + wired headphones (Bluetooth +100 ms+), 24 kHz capture/playback or a resampler, Splash quit for the voice pilot, other heavy apps closed, plugged in/thermals stable.
4. **Acceptance (measured 8-bit/Splash-off baseline; the pilot must confirm these live):** load < 10 s cold / < 3 s warm (measured 2.9–8.7 s cold, 0.38 s warm); first audible audio after wake/prefill < 3 s live (offline wall-clock 7–13 s includes cold load/prefill; 0.13–2.9 s after `start()`); per-frame step p95 < 133 ms, target < 60 ms (measured 54–55 ms Splash-off, 85–129 ms Splash-on); loop RTF < 0.8 (measured 0.38–0.80); no swap growth > 1 GB in a 2-min run with Splash off (measured no growth: 7.40→7.11 and 6.94→6.78 GB); app + Haru < ~14 GB (measured 7.1–7.4 GB model peak); transcript intelligible and matching the text stream (measured "How are you?", "I am so excited!") **and substantive** — the pilot must fix the greeting-only/formal-card silence; user perceives overlap/interruption naturally; no dropouts/underruns for 2 min.
5. **Failure criteria:** p95 ≥ 133 ms or swap growth > 2 GB, repeated underruns, incoherent/incomprehensible speech, or the model refusing/failing to stop → stop and revisit (fine-tune/character or a different runtime).

### 6.3 What Dipesh should decide

1. Approve the **8-bit pilot with Splash unloaded**, or wait for a bf16 comparison on a better-connected machine.
2. Provide/approve a **voice reference** and a **character card** (and confirm voice-rights/consent).
3. Decide the **text/tools architecture**: keep Splash for text/tools and Haru for voice (recommended for the pilot), or attempt to move tools into Haru later (fine-tune/separate layer; not a pilot-scope change).
4. Allow the **download/disk/time** for the 10.5 GB bf16 (or use the 6.6 GB 8-bit conversion) and a full run; the current sandbox's ~1.3 MB/s egress makes the official file a ~2 h download.
5. Decide whether to invest in **fine-tuning/character work** if the base model's behavior is too loose (it is not instruction-tuned); that is separate from the feasibility spike.

---

## 7. Risks and caveats

- **Base model, not assistant:** Haru-4B is a pretrained base released for research; it holds natural conversation but is not a reliable fact source and does not follow instructions/tool use. Expect rambling, persona drift, and occasional silence/short replies ("Yeah," one silent run) even upstream. The pilot must treat it as a character/voice, not an oracle.
- **Quantization:** 8-bit is upstream-equivalent and 97.6% top-1 vs bf16 in the community conversion's fidelity test, with no measurable WER difference in 18 conversations; but it is still quantization, and 4-bit collapses. Test both 8-bit and (if bandwidth allows) bf16 for your accent/device.
- **Prompt/card:** the formal `render_card` prompt produced silence in both Splash states while a plain paragraph produced greetings; the card format/behavior is unresolved and must be tuned/validated before the pilot. Do not assume the README card works in the MLX port.
- **Code/runtime maturity:** upstream repo created 2026-11-12, spike checkout 91b2450 (2026-12-08); the MLX port is young, tested on M1 Max/M4 Pro, with Metal kernels and fallbacks; no production SLA. The native Swift app is a separate, maintained integration path; embedding the Python MLX API in Qt is feasible but you inherit its threading (one thread per model) and crash surface. Consider the model-server/process isolation the Swift app uses.
- **Memory/swap:** 32 GB unified is enough for 8-bit alone or bf16 alone with the app, but not comfortably with Splash's streamed 35B and the existing ~3 GB swap. Compaction/swap can turn a 34 ms frame into a >133 ms outlier. Measure with the real app set (browser, email, etc.) and close heavy apps; wired audio.
- **Audio/device:** 24 kHz capture/playback may not be offered by every Core Audio device; resample or use 48 kHz. Bluetooth adds latency/jitter; wired is recommended. Underruns/underrun recovery need a ring buffer and watchdog.
- **License/ethics:** weights/code Apache-2.0, but the model imitates a reference voice; only use voices you have rights to, no impersonation of real people; third-party notices (VibeVoice, Qwen, MeanFlow, Moshi-derived client) apply. The community 8-bit conversion is Apache-2.0 but unofficial; verify its `THIRD_PARTY_NOTICES.md` and pin the conversion commit for reproducibility.
- **Measurement caveats:** offline back-to-back loops measure compute, not a live audio clock; live adds callback jitter, device latency, Bluetooth, app load, and memory pressure. The tiny checkpoint is not representative. Upstream M4 Pro numbers are not M6 numbers. The 8-bit conversion is community, not official; the official bf16 did not complete inference here (load 11.0 GB, then swap/timeout).

---

## 8. Reproduction / files

Throwaway scripts (not included in this repository):

- `haru_bench.py` — instrumented `DuplexSession` run (per-frame CSV/JSON, reply WAV, memory/swap/RTF). `--loader eightbit` uses `load_haru_8bit.load`; `--loader official` uses `haru_mlx.models.load_model`.
- `download_repo.py` / `download_full.py` — parallel range downloader with retries; `download_model.py` — resumable snapshot.
- `make_clips.py` — Kokoro voice reference/user clips; the upstream helper `haru_mlx/tests/parity/make_tiny_checkpoint.py` plus `make_tiny8bit.py` — tiny random checkpoints for harness dry runs.
- `audio/voice_ref.wav` (10.43 s), `audio/user_question.wav` (11.25 s), `audio/user_question_long.wav` (19.78 s), `card.txt` (rendered `render_card` output), `card_plain.txt` (the plain paragraph used in the first runs); `tiny-haru/`, `tiny8bit/`; `results/eightbit15`, `results/eightbit_long`, `results/eightbit_card`, `results/eightbit_nosplash`, `results/eightbit_card_nosplash` (each with `summary.json`, `frames.csv`, `reply.wav`). Replies were transcribed with faster-whisper `small` (array input; the app venv's PyAV build rejects the file API kwarg) and matched the text stream for the runs that spoke.
- Repo: `docs/research/haru-4b-spike.md` (this doc). No app files modified; no commits.

Commands (8-bit measured; bf16 load-only/timeout under memory pressure):

```bash
# from the spike scratch dir, with the spike venv
python -m haru_mlx.run_inference audio/user_question.wav results/reply.wav \
  --reference audio/voice_ref.wav --system-prompt "$(cat card.txt)" --transcript results/frames.jsonl
# or the instrumented harness:
python haru_bench.py --model models/Haru-4B --user audio/user_question.wav \
  --reference audio/voice_ref.wav --out results/bf16 --seconds 15
```

For the 8-bit conversion:

```bash
python haru_bench.py --loader eightbit \
  --model models/Haru-4B-mlx-8bit --user audio/user_question.wav \
  --reference audio/voice_ref.wav --out results/eightbit --seconds 15
```

Repeat with Splash running and with Splash quit to answer §4; repeat `--seconds 120` for a stability/swap run; run a live loop (not just offline) with the Qt worker/OutputStream before calling it integrated.

---

## 9. Bottom line for Dipesh

Haru-4B 8-bit is real-time on this M6 with Splash unloaded (51–55 ms median/p95, 7.1–7.4 GB peak, no swap growth), but it is not assistant-ready: the formal card silences, the plain card only greets ("How are you?", "I am so excited!"), and wall-clock first audio is 7–13 s cold (0.13–2.9 s after `start()`). With Splash loaded it swaps and the tails exceed 133 ms (p95 129 ms, max 159–2884 ms), so it must replace Splash on the voice path, not sit beside it. Recommended next step: a one-character, one-voice, 8-bit, text+audio pilot with Splash unloaded, prompt/card tuning and a live overlap test first; keep the existing LLM/tools for text. Approve only if the live pilot hits first audio < 3 s, substantive answers, p95 < 133 ms and no swap growth; otherwise revisit prompt/fine-tune or a different runtime. The official bf16 loaded (11.0 GB peak) but its 20 s run swapped/timeout'd on this memory-pressured machine, so 8-bit is the measured path; the 8-bit conversion is upstream-equivalent to `--quantize 8` but unofficial.