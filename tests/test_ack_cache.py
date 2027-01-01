"""Lane W1 (row 2384): cached acknowledgement clips. Fake TTS, tmp dir, no audio, no network."""

import os
import stat

import numpy as np

from jarvis.ack_cache import AckCache, cache_key_parts
from jarvis.stages.base import AudioClip

PHRASES = {"en": ["Okay", "One second"], "hi": ["ठीक है", "एक सेकंड"]}


class Tts:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def synthesize(self, text):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("tts down")
        return AudioClip(samples=np.full(2400, 0.3, dtype=np.float32), sample_rate=24000)


def make(tmp_path, tts=None, parts=None, **kw):
    tts = tts or Tts()
    return AckCache(tts.synthesize, tmp_path / "cache", parts or {"voice": "af_heart", "preset": "none"},
                    PHRASES, **kw), tts


def test_nothing_exists_until_warmed_then_clips_are_cached_private(tmp_path):
    cache, tts = make(tmp_path)
    assert cache.get("en") is None and tts.calls == []  # lazy: a get never synthesizes
    cache.warm_async()
    cache.join(5)
    clip = cache.get("en")
    assert clip is not None and clip.source == "ack" and clip.sample_rate == 24000
    assert sorted(tts.calls) == sorted(["Okay", "One second", "ठीक है", "एक सेकंड"])
    d = tmp_path / "cache"
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    files = list(d.glob("ack-*.wav"))
    assert len(files) == 4 and all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in files)


def test_existing_directory_with_loose_mode_is_tightened(tmp_path):
    d = tmp_path / "cache"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    cache, _ = make(tmp_path)
    cache.warm_async()
    cache.join(5)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700


def test_second_instance_reuses_files_without_synthesizing(tmp_path):
    a, _ = make(tmp_path)
    a.warm_async()
    a.join(5)
    b, tts_b = make(tmp_path)
    assert b.get("hi") is not None  # read from disk
    b.warm_async()
    b.join(5)
    assert tts_b.calls == []


def test_key_changes_with_voice_and_preset(tmp_path):
    a, _ = make(tmp_path, parts={"voice": "af_heart", "preset": "none"})
    a.warm_async()
    a.join(5)
    b, tts_b = make(tmp_path, parts={"voice": "af_heart", "preset": "deep"})
    assert b.get("en") is None  # other preset: other clips
    b.warm_async()
    b.join(5)
    assert len(tts_b.calls) == 4
    assert len(list((tmp_path / "cache").glob("ack-*.wav"))) == 8
    assert a.path_for("Okay") != b.path_for("Okay")


def test_phrases_rotate(tmp_path):
    cache, _ = make(tmp_path)
    cache.warm_async()
    cache.join(5)
    seen = {cache.get("en").samples.tobytes() for _ in range(1)}
    cache._mem["en"] = [AudioClip(np.zeros(10, np.float32), 24000, "ack"), AudioClip(np.ones(10, np.float32), 24000, "ack")]
    firsts = [float(cache.get("en").samples[0]) for _ in range(4)]
    assert set(firsts) == {0.0, 1.0} and seen


def test_synthesis_failure_gives_no_clip_and_no_error(tmp_path):
    cache, _ = make(tmp_path, tts=Tts(fail=True))
    cache.warm_async()
    cache.join(5)
    assert cache.get("en") is None and cache.get("hi") is None


def test_corrupt_cached_file_is_ignored(tmp_path):
    cache, _ = make(tmp_path)
    cache.warm_async()
    cache.join(5)
    for f in (tmp_path / "cache").glob("ack-*.wav"):
        f.write_bytes(b"not a wav")
    again, _ = make(tmp_path)
    assert again.get("en") is None


def test_disabled_cache_never_touches_disk(tmp_path):
    cache, tts = make(tmp_path, enabled=False)
    cache.warm_async()
    cache.join(5)
    assert cache.get("en") is None and tts.calls == [] and not (tmp_path / "cache").exists()


def test_trim_hook_is_applied_to_generated_clips(tmp_path):
    cache, _ = make(tmp_path, post=lambda c: AudioClip(c.samples[:100], c.sample_rate, c.source))
    cache.warm_async()
    cache.join(5)
    assert len(cache.get("en").samples) == 100


def test_cache_key_parts_ignore_secrets_and_cover_voice_choices():
    raw = {"pipeline": {"stages": {"tts": "kokoro"}},
           "tts": {"kokoro": {"voice": "af_heart", "speed": 1.0, "routing": {"hindi_voice": "hf_alpha"}}},
           "voice": {"preset": "calm"}, "voice_selection": {"sarvam": {"api_key_env": "SARVAM_API_KEY"}}}
    parts = cache_key_parts(raw)
    assert parts["voice"] == "af_heart" and parts["hindi_voice"] == "hf_alpha" and parts["preset"] == "calm"
    assert "SARVAM" not in str(parts)
    raw2 = {**raw, "voice": {"preset": "deep"}}
    assert cache_key_parts(raw2) != parts


def test_from_config_flag_and_engine_gate(tmp_path):
    from jarvis.ack_cache import build_ack_cache

    raw = {"pipeline": {"stages": {"tts": "kokoro"}}, "tts": {"kokoro": {"voice": "af_heart"}},
           "acks": {"enabled": True, "dir": str(tmp_path / "c"), "delay_ms": 300}}
    cache = build_ack_cache(raw, Tts().synthesize)
    assert cache is not None and cache.delay_s == 0.3
    assert build_ack_cache({**raw, "acks": {"enabled": False}}, Tts().synthesize) is None
    assert build_ack_cache({}, Tts().synthesize) is None
    sarvam = {**raw, "pipeline": {"stages": {"tts": "sarvam"}}}
    assert build_ack_cache(sarvam, Tts().synthesize) is None  # a paid engine never pre-renders


# ---- wave-1 review fixes (row 2395, rows 14 and 15) ----

import threading  # noqa: E402

from jarvis.ack_cache import live_key_parts  # noqa: E402


def test_key_follows_a_live_voice_change_without_a_rebuild(tmp_path):
    state = {"voice": "af_heart"}
    tts = Tts()
    cache = AckCache(tts.synthesize, tmp_path / "cache", lambda: dict(state), PHRASES)
    cache.warm_async()
    cache.join(5)
    old = cache.get("en")
    assert old is not None
    old_path = cache.path_for("Okay")
    state["voice"] = "bf_emma"  # the user changes the voice while the app runs
    assert cache.path_for("Okay") != old_path
    assert cache.get("en") is None  # NEVER the old voice's ack
    cache.warm_async()
    cache.join(5)
    assert cache.get("en") is not None
    assert len(list((tmp_path / "cache").glob("ack-*.wav"))) == 8  # both voices kept side by side
    state["voice"] = "af_heart"
    assert cache.get("en") is not None and len(tts.calls) == 8  # switching back reuses the files


def test_live_key_parts_read_the_running_tts_stage():
    class Stage:
        voice, speed = "af_heart", 1.0

        class routing:
            hindi_voice = "hf_alpha"

    raw = {"pipeline": {"stages": {"tts": "kokoro"}}, "tts": {"kokoro": {"voice": "af_heart"}},
           "voice": {"preset": "none"}}
    stage = Stage()
    before = live_key_parts(raw, stage)
    stage.voice = "bf_emma"
    assert live_key_parts(raw, stage) != before
    raw2 = {**raw, "voice": {"preset": "calm"}}
    assert live_key_parts(raw2, stage) != live_key_parts(raw, stage)
    assert "key" not in str(live_key_parts(raw, stage)).lower()  # names only, no secrets


def test_warm_async_preloads_so_get_never_reads_the_disk(tmp_path):
    a, _ = make(tmp_path)
    a.warm_async()
    a.join(5)
    b, tts_b = make(tmp_path)  # a restart: the files exist
    b.warm_async()  # nothing to render, but it loads them in the background
    b.join(5)

    def no_disk(*args, **kwargs):
        raise AssertionError("get() read the disk")

    b._load_disk = no_disk
    assert b.get("en") is not None and b.get("hi") is not None and tts_b.calls == []


def test_get_never_reads_the_wav_while_holding_the_lock(tmp_path):
    a, _ = make(tmp_path)
    a.warm_async()
    a.join(5)
    b, _ = make(tmp_path)
    real = b._load_disk
    held = []

    def spy(*args, **kwargs):
        held.append(b._lock.locked())
        return real(*args, **kwargs)

    b._load_disk = spy
    assert b.get("en") is not None
    assert held and not any(held)


def test_two_renders_of_the_same_clip_do_not_corrupt_each_other(tmp_path, monkeypatch):
    gate = threading.Barrier(2, timeout=5)

    class Slow(Tts):
        def synthesize(self, text):
            try:
                gate.wait()  # both threads are inside synth for the same phrase at once
            except threading.BrokenBarrierError:
                pass  # only one thread arrived; carry on
            return super().synthesize(text)

    tts = Slow()
    one, _ = make(tmp_path, tts=tts)
    two, _ = make(tmp_path, tts=tts)
    two.phrases = {"en": ["Okay"]}
    one.phrases = {"en": ["Okay"]}
    seen = []
    real = os.replace

    def spy(src, dst):
        seen.append(os.path.basename(str(src)))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    ts = [threading.Thread(target=c._render_missing) for c in (one, two)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert len(seen) == 2 and seen[0] != seen[1]  # a unique temp name per render, not one per pid
    assert not list((tmp_path / "cache").glob("*.tmp"))
    assert one.path_for("Okay").is_file() and one._readable(one.path_for("Okay"))
    assert stat.S_IMODE(os.stat(one.path_for("Okay")).st_mode) == 0o600


def test_created_parent_directories_are_private_too(tmp_path):
    cache = AckCache(Tts().synthesize, tmp_path / "home" / ".jarvis" / "cache", {"v": 1}, PHRASES)
    cache.warm_async()
    cache.join(5)
    for d in (tmp_path / "home", tmp_path / "home" / ".jarvis", tmp_path / "home" / ".jarvis" / "cache"):
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700, d


def test_an_existing_loose_parent_is_left_alone_except_a_dot_jarvis_folder(tmp_path):
    loose = tmp_path / "shared"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    dot = loose / ".jarvis"
    dot.mkdir(mode=0o755)
    os.chmod(dot, 0o755)
    c0 = AckCache(Tts().synthesize, dot / "cache", {"v": 1}, PHRASES)
    c0.warm_async()
    c0.join(5)
    c = AckCache(Tts().synthesize, dot / "cache", {"v": 2}, PHRASES)
    c.warm_async()
    c.join(5)
    assert stat.S_IMODE(os.stat(loose).st_mode) == 0o755  # not ours: untouched
    assert stat.S_IMODE(os.stat(dot).st_mode) == 0o700  # our own private folder: tightened
