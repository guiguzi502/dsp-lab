"""Tests for dsp.audio: WAV round-trip at three bit depths, level helpers,
signal generators, and the header layout.

No third-party imports.  The WAV header is verified by parsing the bytes with
struct, which is an independent check of what the `wave` module produced.
"""

import math
import os
import struct
import tempfile

import pytest

from dsp import audio

FS = 8000


def tmp_path(name):
    return os.path.join(tempfile.gettempdir(), name)


def sine(n=2000, f=1000.0, amp=0.8):
    return audio.sine(n, FS, f, amp)


# ---------------------------------------------------------------------------
# WAV header
# ---------------------------------------------------------------------------
def test_wav_header_fields():
    p = tmp_path("_dsp_hdr.wav")
    s = sine(1000)
    audio.write_wav(p, s, FS, sampwidth=2, do_normalize=False)
    with open(p, "rb") as f:
        hdr = f.read(44)
    assert hdr[0:4] == b"RIFF"
    assert hdr[8:12] == b"WAVE"
    assert hdr[12:16] == b"fmt "
    assert hdr[20:22] == b"\x01\x00"          # PCM
    ch, = struct.unpack("<H", hdr[22:24])
    rate, = struct.unpack("<I", hdr[24:28])
    bits, = struct.unpack("<H", hdr[34:36])
    assert ch == 1
    assert rate == FS
    assert bits == 16
    # file size field must match the real size
    size, = struct.unpack("<I", hdr[4:8])
    assert size == os.path.getsize(p) - 8
    os.remove(p)


def test_wav_data_length():
    p = tmp_path("_dsp_len.wav")
    n = 1234
    audio.write_wav(p, sine(n), FS, sampwidth=2, do_normalize=False)
    # 44-byte canonical header + 2 bytes per sample
    assert os.path.getsize(p) == 44 + 2 * n
    os.remove(p)


# ---------------------------------------------------------------------------
# round trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("width,quant", [(2, 1.0 / 32767), (4, 1.0 / 2147483647)])
def test_round_trip_within_quantisation(width, quant):
    p = tmp_path("_dsp_rt_%d.wav" % width)
    s = sine(500, amp=0.5)
    audio.write_wav(p, s, FS, sampwidth=width, do_normalize=False)
    back, fs, nch, sw = audio.read_wav(p)
    assert fs == FS and nch == 1 and sw == width
    assert len(back) == len(s)
    assert max(abs(a - b) for a, b in zip(s, back)) < quant * 2
    os.remove(p)


def test_eight_bit_round_trip():
    """8-bit WAV is unsigned with a 128 offset -- the classic trap."""
    p = tmp_path("_dsp_rt8.wav")
    s = sine(500, amp=0.5)
    audio.write_wav(p, s, FS, sampwidth=1, do_normalize=False)
    back, _, _, sw = audio.read_wav(p)
    assert sw == 1
    # 8-bit quantisation step is 2/255
    assert max(abs(a - b) for a, b in zip(s, back)) < 2.0 / 255 * 1.5
    os.remove(p)


def test_round_trip_preserves_zero():
    p = tmp_path("_dsp_zero.wav")
    audio.write_wav(p, [0.0] * 100, FS, sampwidth=2, do_normalize=False)
    back, _, _, _ = audio.read_wav(p)
    assert max(abs(v) for v in back) == 0.0
    os.remove(p)


def test_normalisation_scales_to_peak():
    p = tmp_path("_dsp_norm.wav")
    audio.write_wav(p, [0.25, -0.25, 0.1], FS, sampwidth=2, do_normalize=True)
    back, _, _, _ = audio.read_wav(p)
    assert abs(max(abs(v) for v in back) - 0.98) < 0.01
    os.remove(p)


def test_silence_stays_silent_under_normalisation():
    out = audio.normalize([0.0] * 10)
    assert out == [0.0] * 10


def test_write_creates_missing_directories():
    p = tmp_path(os.path.join("_dsp_nested", "deep", "x.wav"))
    audio.write_wav(p, sine(100), FS)
    assert os.path.isfile(p)
    os.remove(p)
    os.removedirs(os.path.dirname(p))


# ---------------------------------------------------------------------------
# level helpers
# ---------------------------------------------------------------------------
def test_apply_gain_db():
    out = audio.apply_gain_db([1.0, 0.5], -6.0206)
    assert abs(out[0] - 0.5) < 1e-3


def test_clip_report():
    r = audio.clip_report([0.5, 1.0, -1.5, 0.0])
    assert r["peak"] == 1.5
    assert r["clipped"] == 2
    assert r["total"] == 4
    assert abs(r["clipped_pct"] - 50.0) < 1e-12


def test_clip_report_empty():
    r = audio.clip_report([])
    assert r["clipped"] == 0 and r["total"] == 0


# ---------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------
def test_sine_amplitude_and_period():
    s = audio.sine(800, FS, 1000.0, 0.7)
    assert abs(max(abs(v) for v in s) - 0.7) < 1e-3
    # 1000 Hz at 8000 Hz = 8 samples per cycle
    assert abs(s[2] - 0.7) < 1e-9      # sin(pi/2)


def test_sine_sweep_hits_endpoints():
    """A sweep is sampled, so its peak lands within one sample of the
    analytic maximum -- 0.99999998 here, not exactly 1.0."""
    s = audio.sine_sweep(8000, FS, 100.0, 2000.0, "log")
    assert abs(max(abs(v) for v in s) - 1.0) < 1e-6
    # instantaneous frequency must increase: compare zero-crossing spacing
    cross = [i for i in range(1, len(s)) if s[i - 1] < 0 <= s[i]]
    assert (cross[-2] - cross[-3]) < (cross[2] - cross[1])


def test_square_duty_cycle():
    s = audio.square(800, FS, 100.0, 1.0, 0.25)
    pos = sum(1 for v in s if v > 0)
    assert abs(pos / len(s) - 0.25) < 0.02


def test_sawtooth_range():
    s = audio.sawtooth(800, FS, 100.0, 0.9)
    assert max(s) < 0.91
    assert min(s) >= -0.91


def test_white_noise_deterministic():
    a = audio.white_noise(300, seed=5)
    b = audio.white_noise(300, seed=5)
    c = audio.white_noise(300, seed=6)
    assert a == b
    assert a != c


def test_white_noise_amplitude_bound():
    a = audio.white_noise(2000, amp=0.4)
    assert max(abs(v) for v in a) <= 0.4 + 1e-12


def test_mix_sums_and_truncates_to_shortest():
    a = [1.0, 1.0, 1.0]
    b = [0.5, 0.5]
    m = audio.mix(a, b)
    assert len(m) == 2
    assert m == [1.5, 1.5]


def test_mix_with_nothing():
    assert audio.mix() == []


def test_concat_with_gap():
    out = audio.concat([1.0, 2.0], [3.0], gap=0.001, fs=1000)
    assert out == [1.0, 2.0] + [0.0] + [3.0]


def test_duration_samples():
    assert audio.duration_samples(0.5, 8000) == 4000
    assert audio.duration_samples(0.0, 8000) == 0


def test_silence_length():
    assert audio.silence(17) == [0.0] * 17


# ---------------------------------------------------------------------------
# resampling
# ---------------------------------------------------------------------------
def test_resample_identity():
    s = audio.sine(100, FS, 500.0)
    assert audio.resample_linear(s, FS, FS) == s


def test_resample_halves_the_length():
    s = audio.sine(1000, FS, 500.0)
    out = audio.resample_linear(s, FS, FS // 2)
    assert abs(len(out) - 500) <= 1


def test_resample_doubles_the_length():
    s = audio.sine(500, FS, 500.0)
    out = audio.resample_linear(s, FS, FS * 2)
    assert abs(len(out) - 1000) <= 1


def test_resample_preserves_a_low_tone():
    """A 200 Hz tone survives a 2x upsample: still 200 Hz afterwards.

    Counting rising zero crossings over 0.25 s of a 200 Hz tone gives 50.
    """
    s = audio.sine(2000, FS, 200.0)
    up = audio.resample_linear(s, FS, FS * 2)
    cross = sum(1 for i in range(1, len(up)) if up[i - 1] < 0 <= up[i])
    duration = len(up) / (FS * 2.0)
    freq = cross / duration
    assert abs(freq - 200.0) < 5.0, "recovered %.1f Hz" % freq


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_rejects_bad_sample_width():
    with pytest.raises(ValueError):
        audio.write_wav(tmp_path("_bad.wav"), [0.0], FS, sampwidth=3)


def test_read_rejects_non_wav():
    p = tmp_path("_notwav.txt")
    with open(p, "w") as f:
        f.write("hello")
    with pytest.raises(Exception):
        audio.read_wav(p)
    os.remove(p)