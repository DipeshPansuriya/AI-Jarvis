"""P2-03: the eval script's checkpoint/--resume logic, driven by fakes (no models, no audio)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "voice_eval_hindi.py"
spec = importlib.util.spec_from_file_location("voice_eval_hindi_resume", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def _items(n=3):
    return [{"key": f"x-{i}", "variant": "A", "text": f"नमस्ते item {i}", "refs": [f"नमस्ते item {i}"],
             "expect": "hi", "cat": "mixed"} for i in range(1, n + 1)]


def _tts_synth(calls):
    def synth(it, path):
        calls.append(it["key"])
        Path(path).write_bytes(b"RIFF fake")
        return 1.5

    return synth


def test_checkpoint_roundtrip_and_corrupt_file(tmp_path):
    assert ev.load_ckpt(tmp_path) == {"version": 1, "units": {}}
    key, sig = "tts:fake:x-1", ev.unit_sig("fake", "x-1")
    ckpt = ev.load_ckpt(tmp_path)
    ev.put_unit(ckpt, key, sig, row={"key": "x-1"})
    ev.save_ckpt(tmp_path, ckpt)
    assert ev.get_unit(ev.load_ckpt(tmp_path), key, sig)["row"] == {"key": "x-1"}
    assert not (tmp_path / "checkpoint.json.tmp").exists()
    (tmp_path / "checkpoint.json").write_text("{not json", encoding="utf-8")
    assert ev.load_ckpt(tmp_path) == {"version": 1, "units": {}}


def test_save_ckpt_merges_units_written_by_another_process(tmp_path):
    first = ev.load_ckpt(tmp_path)
    ev.put_unit(first, "tts:a", "sig-a", row={"key": "a"})
    ev.save_ckpt(tmp_path, first)
    second = ev.load_ckpt(tmp_path)
    ev.put_unit(second, "tts:b", "sig-b", row={"key": "b"})
    ev.save_ckpt(tmp_path, second)
    assert set(ev.load_ckpt(tmp_path)["units"]) == {"tts:a", "tts:b"}


def test_dataset_signature_tracks_the_fixture_bytes(tmp_path):
    a = tmp_path / "a.json"
    a.write_text("{}", encoding="utf-8")
    b = tmp_path / "b.json"
    b.write_text('{"x": 1}', encoding="utf-8")
    assert ev.dataset_signature(a) == ev.dataset_signature(a)
    assert ev.dataset_signature(a) != ev.dataset_signature(b)


def test_tts_resume_skips_done_items_and_reruns_a_deleted_wav(tmp_path):
    items = _items()
    out = tmp_path / "tts" / "fake"
    out.mkdir(parents=True)
    calls = []
    ckpt = ev.load_ckpt(tmp_path)
    rows, skipped = ev.run_tts_items(items, out, _tts_synth(calls), ckpt, ("fake", "ds"),
                                     save=lambda: ev.save_ckpt(tmp_path, ckpt))
    assert calls == ["x-1", "x-2", "x-3"] and skipped == 0 and len(rows) == 3
    assert all((out / f"{it['key']}.wav").exists() for it in items)

    calls.clear()
    rows2, skipped2 = ev.run_tts_items(items, out, _tts_synth(calls), ev.load_ckpt(tmp_path), ("fake", "ds"),
                                       resume=True)
    assert calls == [] and skipped2 == 3
    assert [r["key"] for r in rows2] == ["x-1", "x-2", "x-3"] and rows2[0]["audio_s"] == 1.5

    (out / "x-2.wav").unlink()
    calls.clear()
    rows3, skipped3 = ev.run_tts_items(items, out, _tts_synth(calls), ev.load_ckpt(tmp_path), ("fake", "ds"),
                                       resume=True)
    assert calls == ["x-2"] and skipped3 == 2 and len(rows3) == 3


def test_tts_resume_reprocesses_after_a_text_or_fixture_change(tmp_path):
    items = _items(1)
    out = tmp_path / "tts" / "fake"
    out.mkdir(parents=True)
    calls = []
    ckpt = ev.load_ckpt(tmp_path)
    ev.run_tts_items(items, out, _tts_synth(calls), ckpt, ("fake", "ds"), save=lambda: ev.save_ckpt(tmp_path, ckpt))

    items[0]["text"] = "नमस्ते changed text"
    calls.clear()
    ev.run_tts_items(items, out, _tts_synth(calls), ev.load_ckpt(tmp_path), ("fake", "ds"), resume=True)
    assert calls == ["x-1"]

    calls.clear()
    ev.run_tts_items(items, out, _tts_synth(calls), ev.load_ckpt(tmp_path), ("fake", "ds2"), resume=True)
    assert calls == ["x-1"]  # a changed fixture signature (new sig prefix) invalidates the unit


def test_tts_failed_items_are_not_recorded(tmp_path):
    items = _items(1)
    out = tmp_path / "tts" / "fake"
    out.mkdir(parents=True)

    def boom(it, path):
        raise RuntimeError("synth failed")

    ckpt = ev.load_ckpt(tmp_path)
    rows, _ = ev.run_tts_items(items, out, boom, ckpt, ("fake", "ds"))
    assert rows[0]["error"].startswith("RuntimeError") and ckpt["units"] == {}

    calls = []
    rows2, skipped = ev.run_tts_items(items, out, _tts_synth(calls), ckpt, ("fake", "ds"), resume=True)
    assert calls == ["x-1"] and skipped == 0 and rows2[0]["error"] is None


def test_asr_resume_skips_judged_clips_and_modes(tmp_path):
    items = {it["key"]: it for it in _items()}
    bdir = tmp_path / "tts" / "fake"
    bdir.mkdir(parents=True)
    meta = []
    for it in items.values():
        (bdir / f"{it['key']}.wav").write_bytes(b"RIFF fake")
        meta.append({"key": it["key"], "error": None})
    calls = []

    def transcribe(it, mode, clip):
        calls.append((it["key"], mode))
        return it["text"], "hi", 0.1

    ckpt = ev.load_ckpt(tmp_path)
    per, skipped = ev.run_asr_items(meta, items, bdir, transcribe, ckpt, ("small", "ds"), ("forced", "auto"),
                                    save=lambda: ev.save_ckpt(tmp_path, ckpt), clip_loader=lambda p: p.name)
    assert len(calls) == 6 and skipped == 0 and len(per) == 3
    assert per["x-1"]["forced"]["cer"] == 0.0 and per["x-1"]["forced"]["lang"] == "hi"

    calls.clear()
    per2, skipped2 = ev.run_asr_items(meta, items, bdir, transcribe, ev.load_ckpt(tmp_path), ("small", "ds"),
                                      ("forced", "auto"), resume=True, clip_loader=lambda p: p.name)
    assert calls == [] and skipped2 == 6 and per2["x-1"]["auto"]["cer"] == 0.0

    calls.clear()
    ev.run_asr_items(meta, items, bdir, transcribe, ev.load_ckpt(tmp_path), ("large", "ds"), ("forced",),
                     resume=True, clip_loader=lambda p: p.name)
    assert len(calls) == 3  # another judge invalidates every clip


def test_stt_resume_skips_transcribed_rows_and_tracks_the_audio(tmp_path):
    items = [{"key": "hi-01", "group": "hi", "say": "Lekha", "text": "नमस्ते", "refs": ["नमस्ते"], "expect": "hi"}]
    clips = {"hi-01": SimpleNamespace(samples=[0] * 1600, sample_rate=16000, duration_s=0.1)}
    calls = []

    def transcribe(it, clip):
        calls.append(it["key"])
        return it["text"], "hi"

    ckpt = ev.load_ckpt(tmp_path)
    rows, skipped = ev.run_stt_mode(items, clips, "auto", transcribe, ckpt, ("small", "ds"),
                                    save=lambda: ev.save_ckpt(tmp_path, ckpt))
    assert calls == ["hi-01"] and skipped == 0 and rows[0]["cer"] == 0.0

    calls.clear()
    rows2, skipped2 = ev.run_stt_mode(items, clips, "auto", transcribe, ev.load_ckpt(tmp_path), ("small", "ds"),
                                      resume=True)
    assert calls == [] and skipped2 == 1 and rows2[0]["text"] == "नमस्ते"

    clips["hi-01"] = SimpleNamespace(samples=[0] * 3200, sample_rate=16000, duration_s=0.2)
    calls.clear()
    ev.run_stt_mode(items, clips, "auto", transcribe, ev.load_ckpt(tmp_path), ("small", "ds"), resume=True)
    assert calls == ["hi-01"]  # a re-recorded clip (different audio) is transcribed again


def test_all_steps_resume_with_a_fake_runner(tmp_path):
    steps = ev.all_steps("small", "/tmp/hindi-report.md")
    assert [s[0] for s in steps] == (["tts"] * len(ev.TTS_BACKENDS) + ["asr"]
                                     + ["stt"] * len((*ev.STT_SIZES, "maya")) + ["report"])
    run = []

    def runner(cmd, name, judge, extra):
        run.append((cmd, name, judge, extra))
        return 0

    ckpt = ev.load_ckpt(tmp_path)
    results = ev.run_all_steps(steps, ckpt, "ds", runner, save=lambda: ev.save_ckpt(tmp_path, ckpt))
    assert len(run) == len(steps) and all(r[2] == "done" for r in results)

    run.clear()
    skipped = ev.run_all_steps(steps, ev.load_ckpt(tmp_path), "ds", runner, resume=True)
    assert run == [] and all(r[2] == "skipped" for r in skipped)

    run.clear()
    one = [("asr", "small", "small", None)]
    artifacts = {("asr", "small"): tmp_path / "missing.json"}
    results = ev.run_all_steps(one, ev.load_ckpt(tmp_path), "ds", runner, resume=True, artifacts=artifacts)
    assert len(run) == 1 and results == [("asr", "small", "done")]  # output went missing, so it ran again


def test_all_steps_do_not_record_a_failed_child(tmp_path):
    step = [("stt", "small", None, None)]
    ckpt = ev.load_ckpt(tmp_path)
    results = ev.run_all_steps(step, ckpt, "ds", lambda *a: 2)
    assert results == [("stt", "small", "failed rc=2")] and ckpt["units"] == {}
    calls = []
    results2 = ev.run_all_steps(step, ckpt, "ds", lambda *a: calls.append(a) or 0, resume=True)
    assert len(calls) == 1 and results2 == [("stt", "small", "done")]


def test_parser_accepts_shared_flags_before_and_after_the_subcommand():
    p = ev.build_parser()
    a = p.parse_args(["--resume", "tts", "--backend", "kokoro_en"])
    assert a.resume is True and a.work == str(ev.DEFAULT_WORK)
    b = p.parse_args(["tts", "--backend", "kokoro_en", "--resume", "--work", "/tmp/x"])
    assert b.resume is True and b.fresh is False and b.work == "/tmp/x"
    c = p.parse_args(["--work", "/tmp/y", "tts", "--backend", "kokoro_en"])
    assert c.work == "/tmp/y" and c.resume is False


def test_prepare_run_fresh_deletes_the_checkpoint_and_rejects_resume(tmp_path):
    path = ev.ckpt_path(tmp_path)
    path.write_text("{}", encoding="utf-8")
    ev.prepare_run(SimpleNamespace(work=str(tmp_path), fresh=True, resume=False))
    assert not path.exists()
    with pytest.raises(SystemExit):
        ev.prepare_run(SimpleNamespace(work=str(tmp_path), fresh=True, resume=True))
