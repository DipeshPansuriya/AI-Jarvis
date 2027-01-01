# Sourced by "Install AI-OS.command" (needs its say()).
# en_core_web_sm is the spaCy model Kokoro's English phonemizer (misaki) loads; without it the
# first English voice turn fails. Also used by scripts/runtime_deps.sh.

EN_HELPER_URL="https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

has_english_helper() {  # PYTHON
  "$1" -c 'import spacy; spacy.load("en_core_web_sm")' >/dev/null 2>&1  # a real load: present is not enough
}

ensure_english_helper() {  # PYTHON UV RUNTIME ; never aborts the install
  has_english_helper "$1" && return 0
  say "deps:    installing en_core_web_sm (English TTS phonemizer)"
  if "$2" pip install --python "$1" --offline "en_core_web_sm @ $EN_HELPER_URL" 2>/dev/null; then
    say "deps:    en_core_web_sm ok (from the uv cache)"
    return 0
  fi
  local wheel="$3/.cache/${EN_HELPER_URL##*/}"
  if mkdir -p "$3/.cache" \
    && curl -fsSL -o "$wheel" "$EN_HELPER_URL" \
    && "$2" pip install --python "$1" "$wheel"; then
    say "deps:    en_core_web_sm ok"
  else
    rm -f "$wheel"
    say "deps:    warning: could not install en_core_web_sm (English TTS will fail; retry online)"
  fi
}

check_english_helper() {  # PYTHON ; prints why and returns 1 when the helper cannot be loaded
  has_english_helper "$1" && return 0
  say "English speech will not work: the helper en_core_web_sm cannot be loaded (missing or broken)."
  say "Fix: go online and run ./\"Install AI-OS.command\" again."
  return 1
}
