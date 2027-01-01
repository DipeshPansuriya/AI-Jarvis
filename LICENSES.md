# AI-Jarvis License Audit (open-source compliance)

**Date:** 2026-12-12  **Branch:** `feat/jarvis-mvp`  **Scope:** every code
dependency in `requirements.lock` / `uv.lock` plus every model artifact and runtime
component in use.

**Standing constraint (Dipesh, 2026-12-12; wake-word update 2026-12-14): OPEN SOURCE ONLY.** Every component below
was license-checked before adoption. "Open source?" = an OSI-approved license. One artifact class is
non-OSI by design: the openWakeWord pre-trained weights are CC BY-NC-SA 4.0 (non-commercial, share-alike,
not OSI-approved) and are used **locally/personally only** - not for commercial, paid, or distributed
builds (Flags §6). The openWakeWord code is Apache-2.0. Copyleft components (GPL/LGPL/MPL) are still open
source but are listed in **Flags** for Mira's decision; nothing was removed or replaced.

**Method:** PyPI JSON API (`license_expression` / classifier / License field) for every
pinned package; Hugging Face model API + GitHub/brew for model weights and runtime
components; bundled-license inspection for native libs. Generated 2026-12-12; wake-word extra added 2026-12-14 (7 packages: openwakeword,
ai-edge-litert, scipy, scikit-learn, threadpoolctl, narwhals, backports-strenum);
browser extra added 2026-12-15 (31 new packages, 54-component closure; licenses read
from the installed distribution metadata); re-run the sweep after any dependency change.

**Summary:** 112 Python packages audited + 7 model artifacts +
4 runtime/system components, plus the 2026-12-15 `[browser]` extra
(31 new Python packages; every one permissive - see the phase 3.2
section). **5 copyleft flags** (all open
source; see Flags). **1 non-OSI / non-commercial artifact class: openWakeWord pre-trained weights
(CC BY-NC-SA 4.0) - local/personal use only, not for commercial/paid/distributed builds;** the
openWakeWord code is Apache-2.0. No other non-OSS or unclear-license component was installed.

---

## Model artifacts (weights)

| Component | License | Open source? | Source URL |
|---|---|---|---|
| faster-whisper `base` weights (Systran/faster-whisper-base, CTranslate2 conv. of OpenAI Whisper) | MIT | Yes | https://huggingface.co/Systran/faster-whisper-base ; weights origin https://github.com/openai/whisper (MIT) |
| Kokoro-82M TTS weights (hexgrad/Kokoro-82M) | Apache-2.0 | Yes | https://huggingface.co/hexgrad/Kokoro-82M |
| Kokoro Hindi voices `hf_beta.pt`, `hm_omega.pt`, `hm_psi.pt` (hexgrad/Kokoro-82M, revision f3ff3571791e39611d31c381e3a41a3af07b4987, `voices/`; added 2026-12-16 with Dipesh's yes, row 2372). Sizes 523420 / 523425 / 523351 B; sha256 63c0a1a6272e98d43f4511bba40e30dd9c8ceaf5f39af869509b9f51a71c503e / b55f02a8e8483fffe0afa566e7d22ed8013acf47ad4f6bbee2795a840155703e / 2f0f055cea4f1083f4ef127ece48d71606347f6557dbb961c0ca5740a2da485b. Existing `hf_alpha.pt` (523425 B) sha256 06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044 | Apache-2.0 (same repo as the line above; the model card is not in the local cache, so the licence text was not re-read here) | Yes | https://huggingface.co/hexgrad/Kokoro-82M/tree/f3ff3571791e39611d31c381e3a41a3af07b4987/voices |
| Splash-served LLM: unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M | Apache-2.0 | Yes | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF |
|   - base model Qwen/Qwen4-35B-A3B | Apache-2.0 | Yes | https://huggingface.co/Qwen/Qwen4-35B-A3B |
| Silero VAD v5 model (bundled in silero-vad wheel) | MIT | Yes | https://github.com/snakers4/silero-vad |
| openWakeWord code (Python package, wake-word detection) | Apache-2.0 | Yes | https://github.com/dscripka/openWakeWord (LICENSE at commit 368c03716d1e92591906a84949bc477f3a834455) |
| openWakeWord pre-trained weights `hey_jarvis_v0.1` + `embedding_model` + `melspectrogram` (v0.5.1, TFLite, ~3.70 MB; local cache only, never committed) | CC BY-NC-SA 4.0 (non-commercial, share-alike; **not** OSI-approved) | No — non-OSI, non-commercial | https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.tflite · https://creativecommons.org/licenses/by-nc-sa/4.0/ |

## Runtime / system components

| Component | License | Open source? | Source URL |
|---|---|---|---|
| Splash local inference engine (inco.ai, brew incoai/tap/splash) | Apache-2.0 | Yes | https://github.com/incoai/splash (Homebrew formula declares Apache-2.0) |
| Ollama (LLM runtime, fallback profile) | MIT | Yes | https://github.com/ollama/ollama |
| PortAudio 19.7.0 (system audio I/O, brew) | MIT | Yes | https://www.portaudio.com (Homebrew formula: MIT; LICENSE.txt in Cellar) |
| sounddevice 0.5.6 (PortAudio Python binding, mic capture) | MIT | Yes | https://github.com/spatialaudio/python-sounddevice |

## Python package dependencies (from requirements.lock)

112 components, one line each. Licenses are SPDX identifiers where PyPI publishes
them; older packages fall back to their License classifier / field.

| Component | Version | License | Open source? | Source URL |
|---|---|---|---|---|
| addict | 2.4.0 | MIT | Yes | https://pypi.org/project/addict/ |
| ai-edge-litert | 2.1.6 | Apache-2.0 | Yes | https://pypi.org/project/ai-edge-litert/ |
| annotated-doc | 0.0.7 | MIT | Yes | https://pypi.org/project/annotated-doc/ |
| annotated-types | 0.8.0 | MIT | Yes | https://pypi.org/project/annotated-types/ |
| anyio | 4.16.0 | MIT | Yes | https://pypi.org/project/anyio/ |
| attrs | 26.1.0 | MIT | Yes | https://pypi.org/project/attrs/ |
| backports-strenum | 1.3.1 | MIT | Yes | https://pypi.org/project/backports-strenum/ |
| av | 19.1.0 | BSD-3-Clause | Yes | https://pypi.org/project/av/ |
| babel | 2.19.0 | BSD-3-Clause | Yes | https://pypi.org/project/babel/ |
| blis | 1.3.4 | BSD-3-Clause | Yes | https://pypi.org/project/blis/ |
| catalogue | 2.0.10 | MIT | Yes | https://pypi.org/project/catalogue/ |
| certifi | 2026.11.20 | MPL-2.0 | Yes (copyleft, file-level) | https://pypi.org/project/certifi/ |
| cffi | 2.1.1 | MIT-0 | Yes | https://pypi.org/project/cffi/ |
| charset-normalizer | 3.5.3 | MIT | Yes | https://pypi.org/project/charset-normalizer/ |
| click | 8.5.1 | BSD-3-Clause | Yes | https://pypi.org/project/click/ |
| cloudpathlib | 0.26.0 | MIT | Yes | https://pypi.org/project/cloudpathlib/ |
| cloudpickle | 3.1.3 | BSD-3-Clause | Yes | https://pypi.org/project/cloudpickle/ |
| confection | 1.3.4 | MIT | Yes | https://pypi.org/project/confection/ |
| csvw | 4.2.0 | Apache-2.0 | Yes | https://pypi.org/project/csvw/ |
| ctranslate2 | 4.9.2 | MIT | Yes | https://pypi.org/project/ctranslate2/ |
| curated-tokenizers | 0.0.10 | MIT | Yes | https://pypi.org/project/curated-tokenizers/ |
| curated-transformers | 0.1.1 | MIT | Yes | https://pypi.org/project/curated-transformers/ |
| cymem | 2.0.16 | MIT | Yes | https://pypi.org/project/cymem/ |
| dlinfo | 2.0.0 | MIT | Yes | https://pypi.org/project/dlinfo/ |
| docopt | 0.6.2 | MIT | Yes | https://pypi.org/project/docopt/ |
| espeakng-loader | 0.2.4 | MIT (wrapper); bundles espeak-ng GPL-3.0-or-later | Yes (bundles copyleft) | https://pypi.org/project/espeakng-loader/ |
| faster-whisper | 1.2.1 | MIT | Yes | https://pypi.org/project/faster-whisper/ |
| filelock | 4.5.1 | MIT | Yes | https://pypi.org/project/filelock/ |
| flatbuffers | 26.12.11 | Apache-2.0 | Yes | https://pypi.org/project/flatbuffers/ |
| fsspec | 2026.9.0 | BSD-3-Clause | Yes | https://pypi.org/project/fsspec/ |
| h11 | 0.16.0 | MIT | Yes | https://pypi.org/project/h11/ |
| hf-xet | 1.8.2 | Apache-2.0 | Yes | https://pypi.org/project/hf-xet/ |
| httpcore2 | 2.18.1 | BSD-3-Clause | Yes | https://pypi.org/project/httpcore2/ |
| httpx2 | 2.18.1 | BSD-3-Clause | Yes | https://pypi.org/project/httpx2/ |
| huggingface-hub | 2.7.0 | Apache-2.0 | Yes | https://pypi.org/project/huggingface-hub/ |
| idna | 3.22 | BSD-3-Clause | Yes | https://pypi.org/project/idna/ |
| iniconfig | 2.3.1 | MIT | Yes | https://pypi.org/project/iniconfig/ |
| isodate | 0.7.2 | BSD-3-Clause | Yes | https://pypi.org/project/isodate/ |
| jinja2 | 3.1.6 | BSD-3-Clause | Yes | https://pypi.org/project/jinja2/ |
| joblib | 1.6.0 | BSD-3-Clause | Yes | https://pypi.org/project/joblib/ |
| jsonschema | 4.26.0 | MIT | Yes | https://pypi.org/project/jsonschema/ |
| jsonschema-specifications | 2025.9.1 | MIT | Yes | https://pypi.org/project/jsonschema-specifications/ |
| kernels | 0.19.1 | Apache-2.0 | Yes | https://pypi.org/project/kernels/ |
| kokoro | 0.9.4 | Apache-2.0 | Yes | https://pypi.org/project/kokoro/ |
| language-tags | 1.3.2 | MIT | Yes | https://pypi.org/project/language-tags/ |
| loguru | 0.8.0 | MIT | Yes | https://pypi.org/project/loguru/ |
| markdown-it-py | 4.3.0 | MIT | Yes | https://pypi.org/project/markdown-it-py/ |
| markupsafe | 3.0.4 | BSD-3-Clause | Yes | https://pypi.org/project/markupsafe/ |
| mdurl | 0.1.2 | MIT | Yes | https://pypi.org/project/mdurl/ |
| misaki | 0.9.4 | Apache-2.0 | Yes | https://pypi.org/project/misaki/ |
| mpmath | 1.3.0 | BSD-3-Clause | Yes | https://pypi.org/project/mpmath/ |
| murmurhash | 1.0.16 | MIT | Yes | https://pypi.org/project/murmurhash/ |
| narwhals | 2.31.0 | MIT | Yes | https://pypi.org/project/narwhals/ |
| networkx | 3.7 | BSD-3-Clause | Yes | https://pypi.org/project/networkx/ |
| num2words | 0.5.14 | LGPL-2.1 | Yes (copyleft) | https://pypi.org/project/num2words/ |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Yes | https://pypi.org/project/numpy/ |
| onnxruntime | 1.32.0 | MIT | Yes | https://pypi.org/project/onnxruntime/ |
| openwakeword | 0.6.0 | Apache-2.0 | Yes | https://pypi.org/project/openwakeword/ (code LICENSE at commit 368c03716d1e92591906a84949bc477f3a834455) |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | Yes | https://pypi.org/project/packaging/ |
| phonemizer-fork | 3.3.2 | GPL-3.0 | Yes (copyleft) | https://pypi.org/project/phonemizer-fork/ |
| pluggy | 1.7.0 | MIT | Yes | https://pypi.org/project/pluggy/ |
| preshed | 3.0.16 | MIT | Yes | https://pypi.org/project/preshed/ |
| protobuf | 7.37.0 | BSD-3-Clause | Yes | https://pypi.org/project/protobuf/ |
| pycparser | 3.12 | BSD-3-Clause | Yes | https://pypi.org/project/pycparser/ |
| pydantic | 2.14.4 | MIT | Yes | https://pypi.org/project/pydantic/ |
| pydantic-core | 2.50.5 | MIT | Yes | https://pypi.org/project/pydantic-core/ |
| pygments | 2.21.0 | BSD-2-Clause | Yes | https://pypi.org/project/pygments/ |
| pyparsing | 3.3.3 | MIT | Yes | https://pypi.org/project/pyparsing/ |
| pytest | 9.2.0 | MIT | Yes | https://pypi.org/project/pytest/ |
| python-dateutil | 4.0.0 | BSD-3-Clause | Yes | https://pypi.org/project/python-dateutil/ |
| pyyaml | 6.0.4 | MIT | Yes | https://pypi.org/project/pyyaml/ |
| rdflib | 7.6.0 | BSD-3-Clause | Yes | https://pypi.org/project/rdflib/ |
| referencing | 0.37.0 | MIT | Yes | https://pypi.org/project/referencing/ |
| regex | 2026.12.10 | Apache-2.0 AND CNRI-Python | Yes | https://pypi.org/project/regex/ |
| requests | 2.34.2 | Apache-2.0 | Yes | https://pypi.org/project/requests/ |
| rfc3986 | 1.5.0 | Apache-2.0 | Yes | https://pypi.org/project/rfc3986/ |
| rich | 15.0.0 | MIT | Yes | https://pypi.org/project/rich/ |
| rpds-py | 2026.9.1 | MIT | Yes | https://pypi.org/project/rpds-py/ |
| safetensors | 0.8.0 | Apache-2.0 | Yes | https://pypi.org/project/safetensors/ |
| segments | 2.4.0 | Apache-2.0 | Yes | https://pypi.org/project/segments/ |
| setuptools | 84.2.1 | MIT | Yes | https://pypi.org/project/setuptools/ |
| shellingham | 1.5.4 | ISC | Yes | https://pypi.org/project/shellingham/ |
| silero-vad | 6.3 | MIT | Yes | https://pypi.org/project/silero-vad/ |
| smart-open | 10.0.4 | MIT | Yes | https://pypi.org/project/smart-open/ |
| sounddevice | 0.5.6 | MIT | Yes | https://pypi.org/project/sounddevice/ |
| spacy | 3.8.21 | MIT | Yes | https://pypi.org/project/spacy/ |
| spacy-curated-transformers | 0.3.1 | MIT | Yes | https://pypi.org/project/spacy-curated-transformers/ |
| spacy-legacy | 3.0.12 | MIT | Yes | https://pypi.org/project/spacy-legacy/ |
| spacy-loggers | 1.0.5 | MIT | Yes | https://pypi.org/project/spacy-loggers/ |
| srsly | 2.5.6 | MIT | Yes | https://pypi.org/project/srsly/ |
| scipy | 1.18.1 | BSD-3-Clause | Yes | https://pypi.org/project/scipy/ |
| scikit-learn | 1.10.0 | BSD-3-Clause | Yes | https://pypi.org/project/scikit-learn/ |
| sympy | 1.14.0 | BSD-3-Clause | Yes | https://pypi.org/project/sympy/ |
| termcolor | 3.4.0 | MIT | Yes | https://pypi.org/project/termcolor/ |
| threadpoolctl | 3.8.0 | BSD-3-Clause | Yes | https://pypi.org/project/threadpoolctl/ |
| thinc | 10.0.0 | MIT | Yes | https://pypi.org/project/thinc/ |
| tokenizers | 0.23.3 | Apache-2.0 | Yes | https://pypi.org/project/tokenizers/ |
| tomlkit | 0.15.3 | MIT | Yes | https://pypi.org/project/tomlkit/ |
| torch | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | Yes | https://pypi.org/project/torch/ |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | Yes (copyleft, file-level) | https://pypi.org/project/tqdm/ |
| transformers | 5.27.1 | Apache-2.0 | Yes | https://pypi.org/project/transformers/ |
| truststore | 0.10.5 | MIT | Yes | https://pypi.org/project/truststore/ |
| typer | 0.29.3 | MIT | Yes | https://pypi.org/project/typer/ |
| typing-extensions | 4.16.0 | PSF-2.0 | Yes | https://pypi.org/project/typing-extensions/ |
| typing-inspection | 0.4.5 | MIT | Yes | https://pypi.org/project/typing-inspection/ |
| tzdata | 2026.6 | Apache-2.0 | Yes | https://pypi.org/project/tzdata/ |
| uritemplate | 4.2.0 | BSD-3-Clause OR Apache-2.0 | Yes | https://pypi.org/project/uritemplate/ |
| urllib3 | 2.8.0 | MIT | Yes | https://pypi.org/project/urllib3/ |
| wasabi | 1.1.3 | MIT | Yes | https://pypi.org/project/wasabi/ |
| weasel | 1.1.0 | MIT | Yes | https://pypi.org/project/weasel/ |
| wrapt | 2.5.2 | BSD-2-Clause | Yes | https://pypi.org/project/wrapt/ |
| en-core-web-sm | 3.8.0 | MIT | Yes | https://github.com/explosion/spacy-models |

---

## Phase 2 components (memory layer, tools layer, image generation)

Added 2026-12-12 per adr-jarvis-phase2-memory-tools.md. The core phase 2 is
stdlib-only (sqlite3, urllib, subprocess, threading, dataclasses). The separate
P1-2 wake-word extra (2026-12-14) adds 7 packages - openwakeword, ai-edge-litert,
scipy, scikit-learn, threadpoolctl, narwhals, backports-strenum - and is the only
dependency change to requirements.lock / uv.lock.

| Component | License | Open source? | Notes / source URL |
|---|---|---|---|
| SQLite (memory.db, reminders.db via stdlib `sqlite3`) | Public domain | Yes | https://www.sqlite.org/about.html |
| FTS5 full-text search (bundled in SQLite) | Public domain | Yes | Bundled with SQLite; verified available in repo venv (sqlite 3.53.1) |
| OpenJarvis patterns (memory ABC shape, scheduler schema, markdown memory files) | Apache-2.0 | Yes | Pattern port, not code adoption; attribution: https://github.com/open-jarvis/OpenJarvis |
| ComfyUI image backend (optional HTTP backend, separate process) | GPL-3.0 | Yes | Copyleft flag below (separate). https://github.com/Comfy-Org/ComfyUI |
| Ollama image CLI backend (`ollama run x/z-image-turbo`) | MIT (Ollama runtime) | Yes | Experimental, CLI-only. https://github.com/ollama/ollama |
| x/z-image-turbo model weights (base: Tongyi-MAI Z-Image-Turbo) | Apache-2.0 | Yes | Verified via HF API 2026-12-12 (license:apache-2.0 tag). https://huggingface.co/Tongyi-MAI/Z-Image-Turbo |
| Jarvis phase 2 code itself (memory.py, tools.py, reminders.py, images.py) | Proprietary to this repo (team-owned) | n/a | Original code; no third-party code copied |

**No paid service introduced** in phase 2: memory is local files + local SQLite,
tools are local, image generation is local (Ollama CLI or local ComfyUI).
The no-paid rule (2026-11-16) holds.

### Phase 2 copyleft flag: ComfyUI (GPL-3.0)

ComfyUI is GPL-3.0. It runs as a **separate process** across an HTTP boundary
(localhost), and Jarvis does not distribute it; GPL obligations trigger on
distribution of ComfyUI itself, not on Jarvis code. Fine for local personal
use either way. Flagged per the standing rule; no action needed unless
AI-Jarvis is distributed AND bundles ComfyUI. The day-1 default image backend
(Ollama CLI, MIT) has no copyleft at all.

---

## Phase 3.1 components (calendar, media, embeddings eval)

Added 2026-12-14 per `adr-jarvis-phase3-plan.md` (WP1, WP2a, WP6a, WP6c).
**No new Python package is installed and `requirements.lock` / `uv.lock` are
unchanged.** Calendar/media code is stdlib-only (`sqlite3`, `urllib`,
`dataclasses`, `threading`); the eval harness uses PyYAML, already a dependency.
PyObjC is an optional, not-installed dependency for the Apple calendar adapter.

| Component | License | Open source? | Notes / source URL |
|---|---|---|---|
| PyObjC core + `pyobjc-framework-EventKit` (optional, **not installed**) | MIT | Yes | Needed only when `calendar.backend: apple`. PyPI JSON: `pyobjc-framework-EventKit` 13.1 license MIT (checked 2026-12-14); `pyobjc-core` is MIT. Install: `uv pip install --python .venv/bin/python pyobjc-framework-EventKit`. Not added to `pyproject.toml`/lock until the calendar is enabled. |
| Apple EventKit framework | macOS system framework | n/a | No separate dependency license; accessed through PyObjC. |
| SQLite FTS5 (eval + memory) | Public domain | Yes | Bundled with SQLite; used read-only against `~/.jarvis/memory.db` in the eval. |
| fal.ai hosted API | Commercial hosted service | n/a (service, not a code dependency) | No Python SDK: the adapter uses stdlib `urllib`. Paid/metered, approved in principle (D10); **no spend in this phase** - the account is locked/unfunded (403 "Exhausted balance"). Key only from `FAL_KEY`/env, never logged. |
| trymindhub | Proprietary web service | No (service, not a dependency) | Manual workflow only; no API and no Jarvis integration, so no OSS/code implication. Paid plan is a human purchase, outside Jarvis caps. See `docs/research/media-inbox-trymindhub.md`. |
| Jarvis phase 3.1 code (`calendar.py`, `media.py`, `embedding_eval.py`, `scripts/eval_embeddings.py`) | Proprietary to this repo (team-owned) | n/a | Original code; no third-party code copied. |

**No paid service was called** in phase 3.1. The only paid component named is
fal.ai, and it ships disabled with mocked tests; the live account is blocked.

---

## Phase 3.2 components (email read-only, browser boundary)

Added 2026-12-15 per `adr-jarvis-phase3-plan.md` (WP3a, WP4a, WP4b).
Email is stdlib `imaplib` + `email` + `html.parser` (no SMTP code exists).
The browser layer defines an interface, a fake backend, guardrails, audit and
a **live local adapter**. browser-use **is installed** (Dipesh approved,
2026-12-15) as the `[browser]` extra; it drives the local Chrome over raw CDP
through its `browser-harness` dependency. No LLM, no Browser Use Cloud, no
API key, telemetry forced off. **Playwright is not installed and not needed**:
browser-use 1.0.12 has no playwright dependency (its 0.x Playwright era is
gone; 1.0 uses `cdp-use`/`browser-harness`).

| Component | License | Open source? | Notes / source URL |
|---|---|---|---|
| Python stdlib `imaplib`, `email`, `html.parser`, `ssl` (email read path) | PSF-2.0 | Yes | Ships with CPython; no external package. https://docs.python.org/3/license.html |
| browser-use **1.0.12** (installed, `[browser]` extra) | MIT | Yes | PyPI JSON API checked 2026-12-15 (Mira): `license_expression` MIT, classifier "OSI Approved :: MIT License". Local-only use: dedicated profile, headless, no cloud key, `ANONYMIZED_TELEMETRY=false`. https://pypi.org/project/browser-use/ |
| browser-harness 0.1.16 (browser-use dependency) | MIT | Yes | Local CDP daemon behind browser-use 1.0. https://pypi.org/project/browser-harness/ |
| Jarvis phase 3.2 code (`mail.py`, `email_setup.py`, `browser.py`, `browser_guard.py`, `untrusted.py`) | Proprietary to this repo (team-owned) | n/a | Original code; no third-party code copied. The injection-pattern list is original. |

### Browser extra: resolved dependency closure (2026-12-15)

`uv pip install --python .venv/bin/python "browser-use==1.0.12"` resolved 54
components (direct + transitive; versions as installed in `.venv`). 23 were
already pinned in `requirements.lock` (three of them changed to satisfy
browser-use pins: `idna` 3.22 → 3.20, `pydantic` 2.14.4 → 2.14.3,
`pydantic-core` 2.50.5 → 2.50.4); the other 31 are new. Every license is
permissive: MIT / BSD / Apache-2.0 / ISC / PSF-2.0 / MIT-CMU. The only
copyleft in the closure is `certifi` MPL-2.0, already flagged in §3 below.
No GPL/LGPL was added, and no cloud SDK magnitude was added: `google-genai`,
`openai` and `mcp` arrive as import-level dependencies of browser-use's
Pydantic AI layer and are never called (no Agent, no model, no API key).

| Component | Version | License | Open source? | Status |
|---|---|---|---|---|
| annotated-types | 0.8.0 | MIT | Yes | already pinned |
| anyio | 4.16.0 | MIT | Yes | already pinned |
| attrs | 26.1.0 | MIT | Yes | already pinned |
| browser-harness | 0.1.16 | MIT | Yes | added by this extra |
| browser-use | 1.0.12 | MIT | Yes | added by this extra |
| cdp-use | 1.4.5 | MIT | Yes | added by this extra |
| certifi | 2026.11.20 | MPL-2.0 | Yes | already pinned (§3 flag) |
| cffi | 2.1.1 | MIT-0 | Yes | already pinned |
| charset-normalizer | 3.5.3 | MIT | Yes | already pinned |
| click | 8.5.1 | BSD-3-Clause | Yes | already pinned |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | Yes | added by this extra |
| distro | 1.9.0 | Apache-2.0 | Yes | added by this extra |
| fetch-use | 0.4.0 | MIT | Yes | added by this extra |
| genai-prices | 0.2.1 | MIT | Yes | added by this extra |
| google-auth | 2.63.6 | Apache-2.0 | Yes | added by this extra |
| google-genai | 2.34.0 | Apache-2.0 | Yes | added by this extra |
| griffelib | 2.4.1 | ISC | Yes | added by this extra |
| h11 | 0.16.0 | MIT | Yes | already pinned |
| httpcore | 1.0.9 | BSD-3-Clause | Yes | added by this extra |
| httpcore2 | 2.18.1 | BSD-3-Clause | Yes | already pinned |
| httpx | 0.29.0 | BSD-3-Clause | Yes | added by this extra |
| httpx2 | 2.18.1 | BSD-3-Clause | Yes | already pinned |
| idna | 3.20 | BSD-3-Clause | Yes | pin changed 3.22 → 3.20 |
| jsonschema | 4.26.0 | MIT | Yes | already pinned |
| jsonschema-specifications | 2025.9.1 | MIT | Yes | already pinned |
| logfire-api | 6.2.0 | MIT | Yes | added by this extra |
| mcp | 2.3.0 | MIT | Yes | added by this extra |
| mcp-types | 2.3.0 | MIT | Yes | added by this extra |
| opentelemetry-api | 1.46.1 | Apache-2.0 | Yes | added by this extra |
| pillow | 13.0.0 | MIT-CMU | Yes | added by this extra |
| pyasn1 | 0.6.5 | BSD-2-Clause | Yes | added by this extra |
| pyasn1-modules | 0.4.2 | BSD | Yes | added by this extra |
| pycparser | 3.12 | BSD-3-Clause | Yes | already pinned |
| pydantic | 2.14.3 | MIT | Yes | pin changed 2.14.4 → 2.14.3 |
| pydantic-ai-slim | 2.66.0 | MIT | Yes | added by this extra |
| pydantic-core | 2.50.4 | MIT | Yes | pin changed 2.50.5 → 2.50.4 |
| pydantic-graph | 2.66.0 | MIT | Yes | added by this extra |
| pyjwt | 2.15.1 | MIT | Yes | added by this extra |
| python-dotenv | 1.2.4 | BSD-3-Clause | Yes | added by this extra |
| python-multipart | 0.0.34 | Apache-2.0 | Yes | added by this extra |
| referencing | 0.37.0 | MIT | Yes | already pinned |
| requests | 2.34.2 | Apache-2.0 | Yes | already pinned |
| rpds-py | 2026.9.1 | MIT | Yes | already pinned |
| sniffio | 1.3.1 | MIT OR Apache-2.0 | Yes | added by this extra |
| sse-starlette | 3.8.0 | BSD-3-Clause | Yes | added by this extra |
| starlette | 1.10.0 | BSD-3-Clause | Yes | added by this extra |
| tenacity | 9.1.4 | Apache-2.0 | Yes | added by this extra |
| truststore | 0.10.5 | MIT | Yes | already pinned |
| typing-extensions | 4.16.0 | PSF-2.0 | Yes | already pinned |
| typing-inspection | 0.4.5 | MIT | Yes | already pinned |
| urllib3 | 2.8.0 | MIT | Yes | already pinned |
| uuid7 | 0.1.0 | MIT | Yes | added by this extra |
| uvicorn | 0.57.0 | BSD-3-Clause | Yes | added by this extra |
| websockets | 15.0.1 | BSD-3-Clause | Yes | added by this extra |

**No paid service and no network call** is involved in phase 3.2 tests: email
tests use a fake imaplib object, browser tests use fixture pages. The live
browser smoke opened two public read-only pages (example.com,
www.wikipedia.org) through the guard; no credential was created, stored or
used, and the audit JSONL holds no query strings or secrets. `uv.lock` now
records the `[browser]` extra (`uv sync --all-extras` on a fresh checkout;
`uv pip install --python .venv/bin/python "browser-use==1.0.12"` is the additive
path used here).

---

## Lane H1 (row 2363, 2026-12-16): optional extra `[mcp]`

**Install approved by Dipesh 2026-12-16 (exactly one package: `mcp`).** `pyproject.toml` gains
`mcp = ["mcp>=2,<3"]`. The package is **MIT** (PyPI `License-Expression` / classifier, read from the
installed distribution metadata, mcp 2.3.0) and was **already installed** in `.venv` and present in
`uv.lock` as a `browser-use` dependency (see the table above), so this extra adds **no new package**
to the environment. Its runtime requirements (anyio MIT, httpx2 BSD-3-Clause, jsonschema MIT,
mcp-types MIT, opentelemetry-api Apache-2.0, pydantic MIT, pyjwt MIT, python-multipart Apache-2.0,
sse-starlette BSD-3-Clause, starlette BSD-3-Clause, typing-extensions PSF-2.0, typing-inspection MIT,
uvicorn BSD-3-Clause) are all permissive and already in the closure; `pywin32` is Windows-only and not
installed. No copyleft added. Use: stdio client only (`src/jarvis/mcp_client.py`), default OFF.

Patterns re-implemented (no code copied) from OpenJarvis (Apache-2.0): tool-loop guard, rate limiter,
MCP adapter and channel interface. ULTRON (CC BY-NC) was read for ideas only; no code or assets used.
The Telegram channel uses only the Python standard library (`urllib`); the Bot API is called over HTTPS.

## Flags (for Mira's decision - nothing removed or replaced)

All flagged components except §6 are **open source** (OSI-approved). They are flagged because they are
**copyleft** (or, for espeakng-loader, carry an unclear upstream bundle), which can matter if AI-Jarvis is
ever **distributed** to others. For local/internal use on Dipesh's machine, copyleft imposes
no practical restriction. §6 is the one non-OSI, non-commercial artifact class: the openWakeWord
weights, used locally/personally only and not cleared for redistribution.

### 1. Strong copyleft (GPL) - in the TTS runtime path
These are transitive dependencies of `kokoro` -> `misaki[en]` (English grapheme-to-phoneme).
They were already in the lockfile before the mic work; the mic change added only
`sounddevice`/`cffi`/`pycparser` (all permissive).
- **phonemizer-fork 3.3.2** - GPL-3.0. Source: https://github.com/bootphon/phonemizer
- **espeak-ng** (bundled native `libespeak-ng.dylib` + `espeak-ng-data` inside
  `espeakng-loader`) - GPL-3.0-or-later. Source: https://github.com/espeak-ng/espeak-ng

### 2. Weak copyleft (LGPL) - in the TTS runtime path
- **num2words 0.5.14** - LGPL-2.1. Source: https://github.com/savoirfairelinux/num2words

### 3. File-level copyleft (MPL) - transitive, not on the voice path
- **certifi** - MPL-2.0 (via `requests`). Source: https://github.com/certifi/python-certifi
- **tqdm** - MPL-2.0 AND MIT. Source: https://github.com/tqdm/tqdm

### 4. Unclear / mixed licensing
- **espeakng-loader 0.2.4** - no license metadata on PyPI. Its GitHub wrapper is MIT
  (https://github.com/thewh1teagle/espeakng-loader), but the wheel **bundles** the
  GPL-3.0-or-later espeak-ng native library and data. Treated as copyleft above; the
  missing PyPI metadata is noted for completeness.

### 5. Weak copyleft (LGPL) - native desktop UI
- **PySide6 / PySide6-Essentials 6.12.1** - LGPL-3.0-only OR GPL-2.0/3.0
  (PyPI `license_expression`, verified 2026-12-15). Used under the LGPL option:
  Qt is dynamically linked and unmodified, so the "replace the library" freedom
  is preserved. Allowed by the OSS-only policy. If AI-OS is ever distributed,
  ship the LGPL text alongside the app. Source: https://pypi.org/project/PySide6/
  and https://www.qt.io/licensing. The runtime installs **PySide6-Essentials**
  only (QtCore/QtGui/QtWidgets); QtWebEngine is never installed or imported.

### 6. Non-OSI / non-commercial weights (local/personal use only)

- **openWakeWord pre-trained models (`hey_jarvis_v0.1`, `embedding_model`, `melspectrogram`) — CC BY-NC-SA 4.0.** Non-commercial and not OSI-approved: permitted for local/personal use on Dipesh's machine only; not for any commercial, paid, or distributed build. Share-alike applies to any modified or retrained weights. The models are downloaded to `~/.cache/jarvis/openwakeword` and verified by sha256, and are never committed to the repo. Source: https://github.com/dscripka/openWakeWord/blob/main/LICENSE (code, Apache-2.0) and the README `# License` section (models, CC BY-NC-SA 4.0); legal text https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en.

### 7. Dual / multi-license (permissive - informational, no action needed)
`numpy`, `torch`, `regex`, `packaging`, `uritemplate` publish combined permissive SPDX
expressions (e.g. `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`). All parts are
OSI permissive; no copyleft, no action.

### 8. Voice presets (Lane V, row 2366)
`src/jarvis/voice_presets.py` uses only **numpy** and **scipy 1.18.1** (BSD-3-Clause), both
already installed; no new dependency. The EQ filters follow the public RBJ audio-EQ cookbook
formulas (own implementation). The preset idea was inspired by a CC BY-NC project, but no code,
prompts or config values were copied from it. `soundfile` and `pedalboard` are not installed
and not used.

### 9. Phone dashboard (Lane H4, row 2368)
- **qrcode 8.3** (optional extra `[phone]`) - BSD-3-Clause per PyPI metadata (checked 2026-12-16;
  wheel `qrcode-8.3-py3-none-any.whl`, pure Python). Its only declared dependencies are `colorama`
  (Windows only) and optional `pillow`/`pypng` extras that are NOT installed. Used only to draw the
  pairing QR in the terminal; without it `jarvis phone pair` still prints the URL. Dipesh approved
  exactly this one install on 2026-12-16 (installed into `.venv`, nothing else).
- TLS uses the system `/usr/bin/openssl` CLI (LibreSSL, ISC/OpenSSL-style) through an argv list and
  Python's stdlib `ssl`: no package added.
- The phone-dashboard idea (QR pairing, HTTPS, expiring tokens) comes from a CC BY-NC project and an
  Apache-2.0 one (auth-middleware pattern); no code, prompts or config values were copied from either.

### Recommendation
If AI-Jarvis stays local/internal: no action, all components are open source.
If it will be distributed: decide whether GPL/LGPL bundling (TTS chain) is acceptable,
or whether to swap the Kokoro G2P path for a permissive alternative. For the wake-word
weights, distribution requires removing them or substituting a separately licensed model -
CC BY-NC-SA 4.0 does not permit commercial/distributed use. **Decision needed
from Mira / Dipesh; nothing has been changed.**
