"""Tests for dsp.stft.

No third-party imports.  The reference values are closed-form identities:
a bin-centred sinusoid must land in exactly one bin, the bin spacing is fs/nfft,
Parseval holds per frame, and the COLA conditions are structural properties.
scipy comparison lives in tools/verify_stft.py.
"""

import math

import pytest

from dsp import stft as S

FS = 8000.0


def tone(n, fs, f, amp=1.0):
    return [amp * math.sin(2 * math.pi * f * i / fs) for i in range(n)]


# ---------------------------------------------------------------------------
# framing
# ---------------------------------------------------------------------------
def test_frame_count_matches_the_hop_arithmetic():
    x = list(range(1000))
    frames, pad = S.frame(x, nfft=64, hop=16, centered=False)
    assert len(frames[0]) == 64
    assert len(frames) == 1 + (1000 - 64) // 16
    assert pad == 0


def test_centered_framing_pads_half_a_window_each_side():
    x = list(range(256))
    frames, pad = S.frame(x, nfft=64, hop=16, centered=True)
    assert pad == 32
    # the first frame is half zeros
    assert frames[0][:32] == [0.0] * 32
    assert frames[0][32:] == [float(v) for v in x[:32]]


def test_short_signal_is_padded_to_one_frame():
    frames, _ = S.frame([1.0, 2.0, 3.0], nfft=64, hop=16, centered=False)
    assert len(frames) == 1
    assert frames[0][:3] == [1.0, 2.0, 3.0]
    assert frames[0][3:] == [0.0] * 61


def test_frame_rejects_bad_parameters():
    with pytest.raises(ValueError):
        S.frame([1, 2, 3], nfft=0, hop=1)
    with pytest.raises(ValueError):
        S.frame([1, 2, 3], nfft=4, hop=0)


def test_frame_times_are_hop_spaced():
    t = S.frame_times(5, hop=64, fs=8000)
    assert t == [0.0, 0.008, 0.016, 0.024, 0.032]


def test_bin_freqs_spacing():
    f = S.bin_freqs(256, 8000.0)
    assert len(f) == 129
    assert abs(f[1] - 8000.0 / 256) < 1e-12
    assert abs(f[-1] - 4000.0) < 1e-12


# ---------------------------------------------------------------------------
# the transform
# ---------------------------------------------------------------------------
def test_bin_centred_tone_occupies_one_bin():
    """1000 Hz with nfft=256 at fs=8000 is exactly bin 32, so the steady-state
    frames must have all their energy there."""
    n = 2048
    x = tone(n, FS, 1000.0)
    r = S.stft(x, FS, nfft=256, hop=64, win="rect")
    mid = r["mag"][len(r["mag"]) // 2]
    peak = max(range(len(mid)), key=lambda k: mid[k])
    assert peak == 32
    # neighbours are zero for a rectangular window on an exact bin
    others = [v for k, v in enumerate(mid) if k not in (32,)]
    assert max(others) < 1e-6 * mid[32]


def test_bin_spacing_scales_with_nfft():
    x = tone(1024, FS, 500.0)
    for nfft in (64, 128, 512):
        r = S.stft(x, FS, nfft=nfft, hop=nfft // 4, win="hann")
        df = r["freqs"][1] - r["freqs"][0]
        assert abs(df - FS / r["nfft_fft"]) < 1e-15


def test_non_power_of_two_nfft_pads_the_fft_only():
    """nfft stays 192 so the window and frame length are 192, but the FFT runs
    at 256 -- the bin spacing must follow 256, not 192."""
    x = tone(2048, FS, 1000.0)
    r = S.stft(x, FS, nfft=192, hop=48, win="hann")
    assert r["nfft"] == 192
    assert r["nfft_fft"] == 256
    assert abs((r["freqs"][1] - r["freqs"][0]) - FS / 256.0) < 1e-12
    assert len(r["mag"][0]) == 129


def test_frame_count_grows_as_hop_shrinks():
    x = tone(2048, FS, 1000.0)
    a = S.stft(x, FS, nfft=256, hop=128, win="hann")["n_frames"]
    b = S.stft(x, FS, nfft=256, hop=64, win="hann")["n_frames"]
    c = S.stft(x, FS, nfft=256, hop=32, win="hann")["n_frames"]
    assert a < b < c


def test_coherent_gain_matches_the_window_sum():
    for win in ("rect", "hann", "hamming", "blackman"):
        r = S.stft(tone(1024, FS, 1000.0), FS, nfft=64, hop=16, win=win)
        from dsp import fir
        assert abs(r["coherent_gain"] - math.fsum(fir.window(win, 64))) < 1e-12


def test_magnitude_is_window_normalised():
    """A full-scale tone must read 0.5 in the one-sided spectrum regardless of
    the window, because the magnitude is divided by the coherent gain."""
    x = tone(4096, FS, 1000.0, amp=1.0)
    for win in ("hann", "hamming", "blackman"):
        r = S.stft(x, FS, nfft=256, hop=64, win=win)
        mid = r["mag"][len(r["mag"]) // 2]
        assert abs(mid[32] - 0.5) < 0.02, "%s peak %.4f" % (win, mid[32])


def test_linearity_in_amplitude():
    a = S.stft(tone(1024, FS, 1000.0, 1.0), FS, 256, 64, "hann")
    b = S.stft(tone(1024, FS, 1000.0, 0.5), FS, 256, 64, "hann")
    ratio = b["mag"][5][32] / a["mag"][5][32]
    assert abs(ratio - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# dB matrix
# ---------------------------------------------------------------------------
def test_db_peaks_at_zero():
    r = S.stft(tone(2048, FS, 1000.0), FS, 256, 64, "hann")
    flat = [v for row in r["db"] for v in row]
    assert abs(max(flat)) < 1e-12


def test_db_floor_is_respected():
    r = S.stft([0.0] * 512, FS, 256, 64, "hann")
    flat = [v for row in r["db"] for v in row]
    assert min(flat) == -120.0
    assert max(flat) == -120.0


def test_power_db_relative_scaling():
    mag = [[1.0, 0.5], [0.1, 0.01]]
    db = S.power_db(mag, floor=-200.0)
    assert abs(db[0][0]) < 1e-12
    assert abs(db[0][1] - 20 * math.log10(0.5)) < 1e-12
    assert abs(db[1][0] - 20 * math.log10(0.1)) < 1e-12


# ---------------------------------------------------------------------------
# COLA
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("win", ["rect", "hann", "hamming", "blackman"])
def test_amplitude_cola_at_75_percent_overlap(win):
    """Hann/Hamming/Blackman are all amplitude-COLA at hop = nfft/4."""
    dev1, _ = S.overlap_add_test(256, 64, win)
    assert dev1 < 1e-9, "%s amplitude COLA dev %.3e" % (win, dev1)


@pytest.mark.parametrize("win", ["rect", "hann", "hamming"])
def test_amplitude_cola_at_50_percent_overlap(win):
    dev1, _ = S.overlap_add_test(256, 128, win)
    assert dev1 < 1e-9, "%s amplitude COLA dev %.3e" % (win, dev1)


def test_rect_is_cola_at_any_hop():
    for hop in (16, 32, 64, 128):
        dev1, dev2 = S.overlap_add_test(256, hop, "rect")
        assert dev1 < 1e-12 and dev2 < 1e-12


def test_hann_power_cola_at_75_percent():
    """WOLA needs sum(w^2) constant, which Hann satisfies at nfft/4."""
    _, dev2 = S.overlap_add_test(256, 64, "hann")
    assert dev2 < 1e-9


def test_blackman_is_not_cola_at_50_percent():
    """Documented property, not a defect: Blackman's mainlobe is too wide for
    half-overlap, so the endpoints do not tile."""
    dev1, _ = S.overlap_add_test(256, 128, "blackman")
    assert dev1 > 0.05


@pytest.mark.parametrize("win", ["hann", "hamming", "blackman"])
def test_no_tapered_window_is_cola_beyond_half_overlap(win):
    """hop > nfft/2 leaves gaps no taper can fill: with hop=192 on nfft=256 a
    point is covered by 1.33 windows, so sum(w[n-mH]) must ripple.  This is the
    reason hop is never set above nfft/2 in practice.

    The README quotes the measured deviations, so pin them here."""
    dev1, _ = S.overlap_add_test(256, 192, win)
    assert dev1 > 0.3, "%s hop=192 dev %.3f should fail COLA" % (win, dev1)


def test_cola_table_matches_readme():
    """The exact 4x3 truth table printed in README.md, asserted row by row."""
    expected = {           # hop: (passing windows, failing windows)
        192: ([], ["rect", "hann", "hamming", "blackman"]),
        128: (["rect", "hann", "hamming"], ["blackman"]),
        64:  (["rect", "hann", "hamming", "blackman"], []),
    }
    for hop, (ok, bad) in expected.items():
        for w in ok:
            dev, _ = S.overlap_add_test(256, hop, w)
            assert dev < 1e-9, "%s hop=%d should be exact, got %.3e" % (w, hop, dev)
        for w in bad:
            dev, _ = S.overlap_add_test(256, hop, w)
            assert dev > 1e-3, "%s hop=%d should fail, got %.3e" % (w, hop, dev)


# ---------------------------------------------------------------------------
# inverse
# ---------------------------------------------------------------------------
def test_inverse_of_a_pure_tone_recovers_the_frequency():
    n = 2048
    x = tone(n, FS, 1000.0)
    r = S.stft(x, FS, 256, 64, "hann")
    y = S.istft(r["mag"], FS, 256, 64, "hann", n_orig=n, pad_left=r["pad_left"],
                nfft_fft=r["nfft_fft"])
    assert len(y) == n
    # find the dominant frequency of the reconstruction
    from dsp import fft as F
    Y = F.rfft_magnitude(y, "zero")
    peak = max(range(len(Y)), key=lambda k: Y[k])
    f_peak = peak * FS / F.next_pow2(n)
    assert abs(f_peak - 1000.0) < 20.0, "recovered %.1f Hz" % f_peak


def test_inverse_preserves_amplitude_scale():
    """A unit-amplitude tone must come back near unit amplitude (magnitude-only
    inversion spreads energy over frames, but the RMS should be comparable)."""
    n = 4096
    x = tone(n, FS, 1000.0)
    r = S.stft(x, FS, 256, 64, "hann")
    y = S.istft(r["mag"], FS, 256, 64, "hann", n_orig=n, pad_left=r["pad_left"],
                nfft_fft=r["nfft_fft"])
    rms_in = math.sqrt(math.fsum(v * v for v in x[512:-512]) / (n - 1024))
    rms_out = math.sqrt(math.fsum(v * v for v in y[512:-512]) / (n - 1024))
    assert 0.3 < rms_out / rms_in < 3.0, "rms ratio %.3f" % (rms_out / rms_in)


# ---------------------------------------------------------------------------
# matrix transposition
# ---------------------------------------------------------------------------
def test_stft_matrix_is_the_transpose():
    x = tone(1024, FS, 1000.0)
    r = S.stft(x, FS, 128, 32, "hann")
    m = S.stft_matrix(x, FS, 128, 32, "hann")
    assert len(m) == r["n_bins"]
    assert len(m[0]) == r["n_frames"]
    for b in (0, 5, r["n_bins"] - 1):
        for f in (0, r["n_frames"] - 1):
            assert abs(m[b][f] - r["mag"][f][b]) < 1e-15


# ---------------------------------------------------------------------------
# synthetic signal generators
# ---------------------------------------------------------------------------
def test_chirp_stays_in_range():
    for kind in ("log", "linear"):
        x = S.signal_chirp(4096, FS, 100.0, 3000.0, kind)
        assert max(abs(v) for v in x) <= 1.0 + 1e-12
        assert len(x) == 4096


def test_chirp_instantaneous_frequency_increases():
    """Zero crossings must get closer together over time."""
    x = S.signal_chirp(4096, FS, 100.0, 3000.0, "log")
    cross = [i for i in range(1, len(x)) if x[i - 1] < 0 <= x[i]]
    first = cross[5] - cross[4]
    last = cross[-5] - cross[-6]
    assert last < first * 0.5


def test_two_tones_sum():
    x = S.signal_two_tones(1000, FS, 440.0, 1200.0, 1.0, 0.5)
    assert abs(max(abs(v) for v in x) - 1.5) < 0.02


def test_am_depth():
    x = S.signal_am(4096, FS, 1000.0, 5.0, 0.8)
    assert max(abs(v) for v in x) <= 1.8 + 1e-12


def test_bursts_are_gated():
    x = S.signal_bursts(4096, FS, 1500.0, 0.25, 0.3)
    assert any(abs(v) > 0.5 for v in x)
    assert any(v == 0.0 for v in x)


def test_noise_is_deterministic_and_bounded():
    a = S.signal_noise(500, seed=7, amp=0.3)
    b = S.signal_noise(500, seed=7, amp=0.3)
    c = S.signal_noise(500, seed=8, amp=0.3)
    assert a == b
    assert a != c
    assert max(abs(v) for v in a) <= 0.3 + 1e-12


# ---------------------------------------------------------------------------
# spectrogram_data bundle
# ---------------------------------------------------------------------------
def test_spectrogram_data_shapes():
    x = tone(2048, FS, 1000.0)
    db, freqs, times, nfft_fft = S.spectrogram_data(x, FS, 256, 64, "hann")
    assert len(db) == len(times)
    assert len(db[0]) == len(freqs)
    assert nfft_fft == 256