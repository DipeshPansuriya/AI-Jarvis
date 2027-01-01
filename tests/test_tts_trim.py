"""Row 2395, review row 16: TTS edge trim keeps soft fricatives, ignores DC offset and fades the cut. Synthetic samples only."""

import numpy as np

from jarvis.stages.base import AudioClip
from jarvis.stages.tts import trim_clip_edges, trim_silence

RATE = 24000


def n(ms):
    return int(RATE * ms / 1000)


def tone(ms, amp, hz=220.0):
    t = np.arange(n(ms)) / RATE
    return (amp * np.cos(2 * np.pi * hz * t)).astype(np.float32)


def clip_of(*parts, dc=0.0):
    return AudioClip(samples=(np.concatenate(parts) + dc).astype(np.float32), sample_rate=RATE, source="t")


def test_a_soft_fricative_below_the_old_absolute_floor_is_not_cut():
    # "s" at 0.003 sits under the old fixed 0.004 floor and was chopped off the word start
    pad = np.zeros(n(300), np.float32)
    s_sound = tone(80, 0.003, hz=6000)
    vowel = tone(300, 0.5)
    out = trim_clip_edges(clip_of(pad, s_sound, vowel, pad), keep_ms=40)
    assert len(out.samples) == n(40) + n(80) + n(300) + n(40)  # the fricative is inside the kept audio
    body = out.samples[n(40): n(40) + n(80)]
    assert float(np.abs(body).max()) > 0.002


def test_the_floor_scales_with_a_quiet_recording():
    pad = np.full(n(300), 1e-5, np.float32)
    soft = tone(80, 0.0004, hz=6000)  # a soft sound in a quiet clip (peak 0.02)
    vowel = tone(300, 0.02)
    out = trim_clip_edges(clip_of(pad, soft, vowel, pad), keep_ms=40)
    assert len(out.samples) == n(40) + n(80) + n(300) + n(40)


def test_a_dc_offset_does_not_switch_the_trim_off():
    pad = np.zeros(n(300), np.float32)
    vowel = tone(300, 0.4)
    plain = trim_clip_edges(clip_of(pad, vowel, pad), keep_ms=40)
    with_dc = trim_clip_edges(clip_of(pad, vowel, pad, dc=0.05), keep_ms=40)
    assert len(with_dc.samples) == len(plain.samples) == n(40) + n(300) + n(40)  # the old floor saw "loud" everywhere


def test_the_cut_edges_fade_so_they_do_not_click():
    hum = tone(300, 0.001, hz=3000)  # a noise floor at the edges, so a hard cut would click
    vowel = tone(300, 0.5)
    out = trim_clip_edges(clip_of(hum, vowel, hum), keep_ms=40).samples
    fade = n(7)
    assert abs(float(out[0])) < 1e-4 and abs(float(out[-1])) < 1e-4  # starts and ends at the resting level
    head = np.abs(out[:fade])
    assert head[fade // 2] <= 0.001 * 0.6 and head[fade - 1] > head[1]  # rising, not a step
    assert np.abs(out[fade: n(40)]).max() > 0.0009  # past the fade the quiet is untouched
    middle = out[n(40): n(40) + n(300)]
    assert np.allclose(middle, vowel)  # the speech itself is untouched


def test_the_fade_goes_to_the_resting_level_so_a_dc_offset_cannot_click():
    hum = tone(300, 0.001, hz=3000)
    vowel = tone(300, 0.5)
    out = trim_clip_edges(clip_of(hum, vowel, hum, dc=0.05), keep_ms=40).samples
    assert abs(float(out[0]) - 0.05) < 1e-4 and abs(float(out[-1]) - 0.05) < 1e-4  # no step to 0


def test_no_fade_is_applied_to_an_edge_that_was_not_cut():
    short = clip_of(np.zeros(n(10), np.float32), tone(300, 0.5), np.zeros(n(20), np.float32))
    out = trim_clip_edges(short, keep_ms=40)
    assert np.array_equal(out.samples, short.samples)  # both edges shorter than keep: untouched, never padded


def test_keep_zero_cuts_to_the_speech_without_touching_it():
    pad = np.zeros(n(300), np.float32)
    vowel = tone(300, 0.5)
    out = trim_clip_edges(clip_of(pad, vowel, pad), keep_ms=0)
    assert len(out.samples) == n(300) and np.allclose(out.samples, vowel)  # no fade eats into the first samples


def test_an_all_silent_or_dead_clip_is_returned_as_it_is():
    silent = clip_of(np.zeros(n(500), np.float32))
    assert trim_clip_edges(silent, keep_ms=40) is silent
    hiss = clip_of(np.full(n(500), 1e-6, np.float32))
    assert trim_clip_edges(hiss, keep_ms=40) is hiss


def test_trim_silence_keeps_its_lengths_with_the_relative_floor():
    x = np.concatenate([np.zeros(1000), np.full(500, 0.3), np.zeros(1000)]).astype(np.float32)
    assert len(trim_silence(x, 100, end=True)) == 1000 + 500 + 100
    assert len(trim_silence(x, 100, end=False)) == 100 + 500 + 1000


def test_an_explicit_absolute_floor_still_works():
    x = np.concatenate([np.zeros(1000), np.full(500, 0.01), np.zeros(1000)]).astype(np.float32)
    assert len(trim_silence(x, 0, end=True, floor=0.05)) == 2500  # nothing above 0.05: untouched
    assert len(trim_silence(x, 0, end=True, floor=0.005)) == 1500
