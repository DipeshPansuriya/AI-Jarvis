# Maya Research models: evaluation and flag-gated switch (2026-12-16)

**Scope:** evaluate `maya-research/maya-transcribe` (Hindi/Hinglish STT) and
`maya-research/maya2-native` (streaming TTS) as replacements for the current
faster-whisper small + Kokoro stack on this machine, and prepare opt-in
adapters (default OFF) with fallback.

**Hardware:** Apple M6, 32 GB unified memory, 12 cores, macOS 27.2.1 arm64.
**Environment:** Python 3.12.14, PyTorch 2.15.0 (CPU/MPS), Transformers 5.27.1,
faster-whisper 1.2.1 (CTranslate2 int8), Kokoro 0.9.4, `maya3` 0.1.0 (git
`c6b3768`) for the TTS engine check. All numbers below were re-measured on
2026-12-16 on an idle machine (load average < 3) with both checkpoints warm in
the HF cache; the earlier lane's numbers are noted where they differ.

**Verdict**

| Stage | Model | Verdict on this M6 | Recommendation |
|---|---|---|---|
| STT | Maya Transcribe 782.4M / 1.565 GB BF16 | **GO** — loads in 2.4-5.5 s, 1.49 GB (bf16) / 2.99 GB (fp32) weights, 0.15-0.41 RTF on 4-16 s clips, mixed and native both work | Enable for `hi_en` only, flag-gated, `style: mixed`, fallback `faster_whisper`; pipeline warms it in a daemon thread. Consider `dtype: bfloat16` on MPS |
| TTS | Maya 2 Native 2.5B / ~4.8 GB on disk | **NO-GO** — engine needs Linux + NVIDIA CUDA 12.8 + Triton; on this M6 it fails at the backbone (transformers 5.27 API mismatch) or at the device gate (`Torch not compiled with CUDA enabled` / `triton is not importable`) | Keep Kokoro. Revisit only on a supported Linux/NVIDIA host or a hosted API |

Overall: **hybrid** — Maya Transcribe STT + the current Kokoro TTS. Do not
switch TTS to Maya 2 on this machine.

## 1. Maya Transcribe (STT) — checkpoint

- 782,426,112 parameters / 611 tensors; `model.safetensors` is
  1,564,928,088 bytes (1.565 GB decimal / 1.472 GiB), stored BF16.
- `Qwen3ASRForConditionalGeneration` via Transformers (no remote code);
  16 kHz mono; 30 s hard limit per clip; `style: native|mixed` prompt;
  Apache-2.0.
- The style is a request, not a detection: the adapter always sends one and
  echoes it in `Transcript.script` so the LLM/TTS layer can see which script
  produced the text.

## 2. Load, memory, and latency (re-measured)

Load and peak RSS were measured in separate processes per device/dtype with a
timed loader; `ru_maxrss` is the process peak. Weights are the sum of parameter
numels x element size after the load.

| Device / dtype | Load | Weights in memory | Peak RSS | Notes |
|---|---:|---:|---:|---|
| MPS, float32 (adapter default) | 3.96-5.54 s | 2,985 MB | 4,971-4,975 MB | fp32 doubles the BF16 checkpoint |
| MPS, bfloat16 | 2.35-4.17 s | 1,492 MB | 748 MB (host; weights on MPS) | ~1.7x faster on 16 s audio |
| CPU, float32 (12 threads) | 4.35 s | 2,985 MB | 4,975 MB | mixed is ~real-time; native is close behind |

The earlier pass reported 1.95-2.74 GB peak RSS for fp32. That is below the
2.99 GB fp32 weight footprint, so it was not reproducible here; the numbers
above include the mmap'd checkpoint and framework overhead. bf16 keeps the
weights at 1.49 GB and the host RSS at ~0.75 GB because the tensors live on
MPS.

Latency (wall time per clip; RTF = seconds / audio seconds). MPS fp32 is the
median of 2 runs; bf16 and CPU are single runs.

| Clip | MPS fp32 mixed | MPS fp32 native | MPS bf16 mixed | MPS bf16 native | CPU fp32 mixed | CPU fp32 native |
|---|---:|---:|---:|---:|---:|---:|
| hi 4.0 s | 0.284-0.290 | 0.320-0.321 | 0.209 | 0.188 | 0.380 | 0.411 |
| hi 8.0 s | 0.260-0.264 | 0.276-0.281 | 0.150 | 0.161 | 0.335 | 0.354 |
| hi 16.0 s | 0.269-0.271 | 0.291-0.300 | 0.183 | 0.161 | 0.369 | 0.396 |
| Hinglish 3.95 s | 0.089-0.090 | 0.266 | 0.059 | 0.160 | 0.121 | 0.342 |

The 16 s clip generates 218 tokens (mixed) / 232 (native) at both dtypes, so
the timing is real inference, not truncation. The synthetic Hinglish clip is
mostly English tokens (16 mixed / 54 native), which is why its RTF is much
lower.

**First generation after load.** On MPS fp32, the first inference with no
warmup cost 0.46 s (mixed) / 1.03 s (native) for the 3.95 s clip; bf16 was
0.88 s / 0.60 s. The earlier pass's ~20 s one-time MPS compile is not
reproducible in this environment. The pipeline warmup still matters because it
hides the ~4-6 s weight load before the first turn; the first turn after
enabling should not pay a 20 s compile.

**30 s chunking.** A 35 s clip (the 7.76 s sample tiled) splits into 30 s + 5 s
and joins with a space: 2 model calls, 10.06 s on MPS fp32, 14.26 s on CPU
fp32, 6.03 s on MPS bf16. The tiled source repeats the sentence, so the
transcript repeats by construction.

**Baseline (current stack, re-measured).** faster-whisper `small` int8, CPU,
4 threads, beam 5, warm cache: load 0.64 s / 838 MB; the 7.76 s sample in
3.46-3.53 s (RTF 0.446-0.455). Maya mixed on CPU is ~1.3x faster on this clip
(2.60 s, RTF 0.335); on MPS it is ~1.7x faster (2.05 s, RTF 0.264). The earlier
pass's 2.61 s / 4.54 s baseline was slower (cold/loaded conditions); the
comparison direction is unchanged. Maya also preserves Latin English and spells
numbers out, where faster-whisper mangles them (`पैंटालिस`, `म्जी`, `इस्मुमभाई`).

## 3. Transcripts and script behavior

Real model through the adapter, `style` as shown, unless noted. The 7.76 s
clip is the Hindi sample shipped with Maya 2; the 3.95 s clip is synthetic
Kokoro (af_heart) reading Latin-script Hinglish; the 8 s clip is the English
sample shipped with Maya 2.

**Hindi sample, mixed** (Latin English retained):
`क्या आपका वर्तमान पता पैंतालीस एमजी road अंधेरी east मुंबई चार शून्य शून्य शून्य छः नौ है यदि हाँ तो एक दबाएँ`

**Hindi sample, native** (all Devanagari):
`क्या आपका वर्तमान पता पैंतालीस एमजी रोड अंधेरी ईस्ट मुंबई चार शून्य शून्य शून्य छः नौ है यदि हाँ तो एक दबाएँ`

**Synthetic Hinglish, mixed:**
`जार्विस payment pending high please check your account balance`
(the synthetic "hai" was heard as "high"; Kokoro's pronunciation, not a model
fault).

**Synthetic Hinglish, native:**
`जार्विस पेमेंट पेंडिंग हाई प्लीज़ चेक योर अकाउंट बैलेंस`

**English sample, mixed** (8.0 s, 0.62 s, RTF 0.078):
`the emi for your home loan is due by 12 october 2024 please ensure your account has sufficient funds`

**English sample, native** (8.0 s, 2.43 s, RTF 0.304) — transliterates to
Devanagari:
`दी ईएमआई फॉर योर होम लोन इज़ ड्यू बाय ट्वेल्व ऑक्टोबर टू थाउज़ेंड ट्वेंटी फोर प्लीज़ इंश्योर योर अकाउंट हैज़ सफिशिएंट फंड्स`

Numbers are spelled out (`45` -> `पैंतालीस`, `400069` -> `चार शून्य ...`), which
is fluent but differs from the card's reference spelling. English-only was not
evaluated by the model card; mixed handled this clip and native transliterated
it. The 35 s tiled fixture repeats the tiled sentence (see §2).

**Streaming.** The Transformers checkpoint does complete-clip `generate` only.
The card says the architecture supports streaming via a compatible serving
backend (vLLM), but that is not a tested deployment recipe here. For voice,
use push-to-talk/short turns; there are no partial transcripts in this
adapter. The 30 s split is a guard for long UI recordings, not a streaming
implementation.

## 4. Maya 2 Native (TTS) — blocked

- Checkpoint: 2.50B unique params (card), 731 tensors in the index; two
  safetensors shards of 4,768.4 MB + 4.6 MB (4,773 MB) plus a 28.7 MB backbone
  and 15.4 MB codec assets — ~4.82 GB on disk, versus the card's ~5.0 GB BF16.
  12 languages (as bn en gu hi kn ml mr or pa ta te), 24 kHz, 80 ms frames,
  20 built-in voices, `stream()` yields int16 PCM, `generate()` returns
  float32, Apache-2.0.
- Engine: `maya3` 0.1.0 from the official git repo (not PyPI), pins
  torch==2.8.0, torchaudio==2.8.0, transformers==5.6.2, tokenizers<0.23,
  speechbrain==1.1.2, huggingface_hub>=1.0. There are no macOS arm64 wheels
  for torch 2.8.0, so the engine cannot be installed with its pinned stack
  here.

**What ran / what blocked.** `import maya3` succeeds (0.46 s) with the shipped
torch 2.15.0 / transformers 5.27.1, but
`Maya3TTS.from_pretrained(..., device="cuda")` fails after 1.4 s with
`TypeError: Qwen3RotaryEmbedding.compute_default_rope_parameters() takes 1
positional argument but 2 were given` — a transformers 5.27 vs maya3 0.1.0 API
mismatch, before the device check. With the engine's pinned transformers 5.6.2
stack (measured by the first lane), `device="cuda"` fails in
`load_model_for_eval` -> `Module.to` with `AssertionError: Torch not compiled
with CUDA enabled`, and `device="cpu"` loads the 5 GB checkpoint then fails in
`Engine._build_fast` -> `serve.fast_backbone` with
`RuntimeError: triton is not importable`.

Static evidence agrees: `maya3/engine.py` hardcodes `attention="triton"` and
uses `torch.cuda.Event`, `pin_memory`, and `torch.cuda.synchronize`;
`StaticBackbone` has an unexposed `"gather"` fallback, but the engine does not
surface it and the rest of the hot path is CUDA-only. The official
`AGENT_GUIDE.md` states Linux + Python 3.10-3.12 + NVIDIA CUDA 12.8 and does
not claim CPU, MPS, or MLX support.

No `generate()`/`stream()` measurement was possible: the engine cannot
initialize on this machine. No local Maya 2 audition audio was generated; the
12 sample WAVs in the checkpoint (`hi_ritvik.wav`, `en_siddhant.wav`, and ten
other language samples) plus the model card are the available audition material.
The adapter is mock-tested anyway: on this host selecting `maya2` fails at load
and falls back to Kokoro with one warning (or raises when no fallback is
configured). It is a no-op in practice here, not a working TTS.

## 5. Integration: flag-gated switch, default OFF

Implemented and verified; the shipped config keeps `faster_whisper` + `kokoro`.

- `src/jarvis/stages/maya_stt.py` — `MayaTranscribeStt`: lazy load, 16 kHz
  resample, 30 s chunking, `style` prompt, `Transcript.script`
  (`native`/`mixed`), optional per-clip fallback, `warmup()`.
- `src/jarvis/stages/maya_tts.py` — `Maya2Tts`: lazy engine load,
  `generate` -> `AudioClip` (24 kHz), `stream_synthesize` -> per-chunk clips
  (int16 -> float32), speed fixed at 1.0, optional fallback.
- `src/jarvis/stages/__init__.py` — registry entries `maya_transcribe` /
  `maya2`; `build_stt`/`build_tts` construct the fallback eagerly (lazy model)
  and the adapter falls back per request with one warning.
- `src/jarvis/stages/base.py` — `Transcript.script` field (default `None`, so
  older three-arg constructions and other adapters are unchanged).
- `src/jarvis/pipeline.py` — starts an STT daemon warmup next to the existing
  TTS warmup; stages without `warmup()` are skipped.
- `config/jarvis.yaml` — `maya.enabled: false`, `maya.stt`/`maya.tts`
  sections. Default pipeline stays `faster_whisper` + `kokoro`;
  `voice_selection.provider` stays `kokoro` (the fallback). `maya2` is an
  advanced config-only stage: the Settings UI does not expose it, and the
  validator requires `maya.enabled: true` when `pipeline.stages.tts: maya2`.
- `tests/test_maya_voice.py` — 24 fake/mock tests + 1 opt-in real-model test;
  `tests/test_pipeline_tts_warmup.py` — STT prefetch ordering test.

Enable STT only (recommended experiment):

```yaml
pipeline:
  stages:
    stt: maya_transcribe
maya:
  enabled: true
  stt:
    style: mixed        # keep this with Kokoro; native needs a Devanagari TTS
    fallback_to: faster_whisper
    # dtype: bfloat16   # optional on MPS: ~1.7x faster on 16 s, 1.49 GB weights
# tts stays kokoro
```

Enable TTS only on a supported Linux/NVIDIA host (not this M6):

```yaml
pipeline:
  stages:
    tts: maya2
maya:
  enabled: true
  tts:
    fallback_to: kokoro
# the official maya3 engine must be installed in the app/helper environment
```

Fallback semantics: construction never downloads/loads; if loading or inference
raises and a fallback was configured, the fallback handles that clip and one
`RuntimeWarning` is emitted. If no fallback is configured, the error is raised
with the CUDA/Triton requirement for Maya 2 (or the load error for Maya
Transcribe). Pipeline warmup failures are suppressed; the real turn retries or
falls back. With the current environment, `maya2` fails at engine load with the
RoPE/device error above and falls back per request.

Script behaviour: `style: mixed` returns Hindi in Devanagari and English in
Latin; `native` returns all Devanagari (including transliterated English). The
script is echoed in `Transcript.script`; the LLM sees the text. With Kokoro,
keep `mixed` — Kokoro cannot speak Devanagari, so `native` must be paired with
a Devanagari-capable TTS (Maya 2 on supported hardware, not Kokoro). Maya 2
takes an explicit `lang` code (`hi`) and passes text through unchanged
(Devanagari and Latin Hinglish are both valid); its normalizer handles
digits/currency/URLs. `stream_synthesize()` is exposed but the current pipeline
still calls `synthesize()` sentence-by-sentence; wiring chunk playback into the
pipeline is a separate change.

## 6. Tests / reproduction

Default suite (no downloads, no heavy inference):

```
.venv/bin/python -m pytest tests/test_maya_voice.py tests/test_pipeline_tts_warmup.py \
  tests/test_config.py tests/test_stage_build.py tests/test_voice_settings.py -q
# 128 passed, 1 skipped (opt-in real-model test)
```

Opt-in real model (uses the cached 1.565 GB checkpoint, loads MPS, warms once):

```
JARVIS_MAYA_INTEGRATION=1 .venv/bin/python -m pytest \
  tests/test_maya_voice.py::test_maya_transcribe_real_model_mixed_opt_in -q
# 1 passed in 8.18s; mixed transcript contains पैंतालीस / मुंबई
```

Broad unit suite (`-m "not integration and not live"`, excluding the two
files that abort the interpreter only under full-suite memory/order
conditions): 776 passed, 7 skipped. The 10 failures in
`tests/test_multi_mail_calendar.py` and `tests/test_wake_openwakeword.py`
reproduce on the base commit `f2c9142` (29 passed / 10 failed there), so they
are pre-existing/environmental, not from this diff. `tests/test_desktop.py` and
`tests/test_embedding_eval.py` pass alone (6 and 21 passed) but abort with
SIGTRAP when run after other tests in the full suite; also unrelated to this
diff. The targeted Maya/config/pipeline/voice subset is green.

Manual audition/validation (real model, cached checkpoint):

```
.venv/bin/python - <<'PY'
from jarvis.io import read_wav
from jarvis.stages.maya_stt import MayaTranscribeStt
stt = MayaTranscribeStt({"model": "maya-research/maya-transcribe",
                        "style": "mixed", "language": "Hindi",
                        "max_seconds": 30, "device": "mps", "dtype": "float32"})
stt.warmup()
print(stt.transcribe(read_wav("path/to/hindi.wav")).text)
PY
```

For Maya 2 on a supported host, install the official engine per its
`AGENT_GUIDE.md` (Linux, Python 3.10-3.12, CUDA 12.8), then audition
`samples/hi_ritvik.wav`'s text with `voice="Ahana", lang="hi", normalize=True`;
compare against the shipped sample rather than assuming parity.

## 7. Gaps / risks

- Maya Transcribe: no natural-speech WER reproduced; the card reports 19.94%
  Hindi phone audio and 16.97% code-mix; English-only was not evaluated by the
  card; 30 s cap and no streaming/partial transcripts in this checkpoint;
  number formatting spells out digits; only four clips were measured (two
  synthetic/English plus the card sample); fp32 costs ~3 GB weights / ~5 GB
  peak RSS — `dtype: bfloat16` halves weights and is faster on long clips but
  is not the precision the card validates on MPS; first-generation cost is
  sub-second here, not ~20 s (the earlier table was measured under load).
- Maya 2: not run on this hardware at all; there are two blocker layers (the
  pinned torch/transformers stack has no macOS wheels and maya3 0.1.0 is
  incompatible with transformers 5.27.1, and the engine is CUDA/Triton-only);
  no CPU/MPS/MLX path; ~4.8 GB on disk is needed even to discover the blocker;
  no local audition audio was possible.
- The `maya2` stage is config-only (not in the Settings UI) and the config
  validator requires `maya.enabled: true`; `voice_selection.provider` remains
  the fallback provider. Enabling `maya2` without the engine starts fine (lazy
  adapter) and falls back per request with a warning.
- Streaming TTS (`stream_synthesize`) is not wired into playback; the pipeline
  keeps the sentence-by-sentence `synthesize` path.
- RTF numbers are single-machine, single-operator, and vary with load; the
  earlier pass's higher RTFs are a conservative upper bound, not a contradiction.

## 8. Recommendation

Ship Maya Transcribe STT flag-gated (default OFF) for `hi_en`, `style: mixed`,
fallback `faster_whisper`, with the pipeline warmup; keep Kokoro TTS. Consider
`dtype: bfloat16` on MPS after a one-run validation (≈1.7x faster on 16 s,
1.49 GB weights, ~0.75 GB host RSS). Treat Maya 2 as a Linux/NVIDIA-only option
or a hosted API; do not enable it on this M6. Overall: **hybrid** — Maya
Transcribe STT + Kokoro TTS, with the switch OFF until a human auditions real
Hindi/Hinglish calls.