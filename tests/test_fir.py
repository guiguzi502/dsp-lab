"""Numeric tests for dsp.fir.

Everything here runs on the bare runtime interpreter: the reference is either a
closed-form property (window symmetry, DC gain, group delay, linear phase) or a
second independent implementation inside the package (freqresp_direct vs
freqresp_poly vs freqresp_fft).  scipy comparison is in tools/verify_fir.py.
"""

import math

import pytest

from dsp import fir

FS = 8000.0
FC = 1000.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def peak_stopband_db(h, from_hz=1.5 * FC, npts=8192):
    """Peak stopband level from from_hz to Nyquist, via the package's own
    frequency-response engine on a uniform grid."""
    H = fir.freqresp(h, npts=npts)
    db = fir.magnitude_db(H)
    fs_hz = FS
    i0 = int(math.ceil(from_hz / fs_hz * npts))
    return max(db[i0:npts // 2 + 1])


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["rect", "hann", "hamming", "blackman"])
def test_window_length(name):
    for n in (1, 2, 3, 17, 64, 101):
        assert len(fir.window(name, n)) == n


@pytest.mark.parametrize("name", ["hann", "hamming", "blackman"])
def test_symmetric_window_is_palindromic(name):
    w = fir.window(name, 65, periodic=False)
    assert max(abs(a - b) for a, b in zip(w, w[::-1])) < 1e-15


@pytest.mark.parametrize("name", ["hann", "hamming", "blackman"])
def test_window_bounds(name):
    w = fir.window(name, 129, periodic=False)
    assert min(w) >= -1e-15
    assert max(w) <= 1.0 + 1e-15


def test_rect_window_is_all_ones():
    assert fir.window("rect", 9) == [1.0] * 9


def test_hann_endpoints_are_zero():
    w = fir.window("hann", 33, periodic=False)
    assert abs(w[0]) < 1e-15 and abs(w[-1]) < 1e-15


def test_hamming_endpoints_are_008():
    w = fir.window("hamming", 33, periodic=False)
    assert abs(w[0] - 0.08) < 1e-15
    assert abs(w[-1] - 0.08) < 1e-15


def test_blackman_endpoints_near_zero():
    w = fir.window("blackman", 33, periodic=False)
    assert abs(w[0]) < 1e-15 and abs(w[-1]) < 1e-15


def test_periodic_and_symmetric_differ_by_the_expected_ratio():
    """Periodic uses denominator n, symmetric uses n-1."""
    n = 64
    a = fir.window("hann", n, periodic=True)
    b = fir.window("hann", n, periodic=False)
    for i in range(1, n - 1):
        ra = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)
        rb = 0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1))
        assert abs(a[i] - ra) < 1e-15
        assert abs(b[i] - rb) < 1e-15


def test_kaiser_at_beta_zero_is_rect():
    w = fir.window("kaiser", 33, beta=0.0)
    assert max(abs(v - 1.0) for v in w) < 1e-14


def test_kaiser_is_symmetric():
    w = fir.window("kaiser", 33, beta=5.0)
    assert max(abs(a - b) for a, b in zip(w, w[::-1])) < 1e-14


def test_kaiser_beta_monotonic():
    betas = [fir.kaiser_beta(a) for a in (30, 50, 60, 80, 100)]
    assert all(betas[i] < betas[i + 1] for i in range(len(betas) - 1))
    assert fir.kaiser_beta(20) == 0.0


def test_kaiser_beta_known_values():
    assert abs(fir.kaiser_beta(60) - 5.6533) < 1e-3
    assert abs(fir.kaiser_beta(80) - 7.8573) < 1e-3


def test_bessel_i0_known_values():
    assert abs(fir._bessel_i0(0.0) - 1.0) < 1e-15
    # I0(1) = 1.2660658777520084
    assert abs(fir._bessel_i0(1.0) - 1.2660658777520084) < 1e-13
    # I0(5) = 27.239871823604442
    assert abs(fir._bessel_i0(5.0) - 27.239871823604442) < 1e-10


def test_unknown_window_raises():
    with pytest.raises(ValueError):
        fir.window("triangular", 32)


# ---------------------------------------------------------------------------
# ideal prototype
# ---------------------------------------------------------------------------
def test_ideal_lowpass_centre_value():
    n, fc, fs = 51, 1000.0, 8000.0
    hd = fir.ideal_lowpass(n, fc, fs)
    wc = 2 * math.pi * fc / fs
    assert abs(hd[25] - wc / math.pi) < 1e-15


def test_ideal_lowpass_is_even_symmetric():
    hd = fir.ideal_lowpass(51, 1000.0, 8000.0)
    assert max(abs(a - b) for a, b in zip(hd, hd[::-1])) < 1e-15


def test_ideal_lowpass_untruncated_dc_gain_is_one():
    """A very long sinc must sum to 1 (the definition of the cutoff)."""
    n = 20001
    hd = fir.ideal_lowpass(n, 1000.0, 8000.0)
    assert abs(math.fsum(hd) - 1.0) < 2e-3


# ---------------------------------------------------------------------------
# design properties
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("win", ["rect", "hann", "hamming", "blackman"])
def test_lowpass_has_unity_dc_gain(win):
    h = fir.lowpass(101, FC, FS, win)
    assert abs(math.fsum(h) - 1.0) < 1e-12


@pytest.mark.parametrize("win", ["hann", "hamming", "blackman"])
def test_lowpass_is_linear_phase(win):
    """Symmetric taps -> exact linear phase -> flat group delay."""
    n = 101
    h = fir.lowpass(n, FC, FS, win)
    assert max(abs(a - b) for a, b in zip(h, h[::-1])) < 1e-15
    gd = fir.group_delay(h, npts=128)
    H = fir.freqresp(h, npts=128)
    mag = [abs(v) for v in H]
    top = max(mag)
    devs = [abs(g - (n - 1) / 2.0) for g, m in zip(gd, mag) if m > 0.05 * top]
    assert max(devs) < 1e-3


def test_lowpass_dc_is_unity_and_nyquist_is_null():
    h = fir.lowpass(101, FC, FS, "hamming")
    assert abs(fir.freqresp_direct(h, [0.0])[0] - 1.0) < 1e-12
    # lowpass with even symmetry has a zero at Nyquist for odd tap counts
    assert abs(fir.freqresp_direct(h, [math.pi])[0]) < 1e-3


def test_lowpass_minus6db_near_cutoff():
    for win in ("hamming", "blackman"):
        h = fir.lowpass(301, FC, FS, win)
        m = fir.analyze(h, FS, FC, npts=8192)
        assert abs(m["minus6db_hz"] - FC) < 20.0


# ---------------------------------------------------------------------------
# the two acceptance gates
# ---------------------------------------------------------------------------
def test_hamming_meets_minus_55db():
    h = fir.lowpass(51, FC, FS, "hamming")
    sb = peak_stopband_db(h)
    assert sb <= -55.0, "hamming stopband %.2f dB is short of -55" % sb


def test_blackman_meets_minus_70db():
    h = fir.lowpass(51, FC, FS, "blackman")
    sb = peak_stopband_db(h)
    assert sb <= -70.0, "blackman stopband %.2f dB is short of -70" % sb


def test_rect_keeps_the_worst_stopband_of_any_window():
    """Rectangular windows have ~-13 dB first sidelobes.  Measured from 1.5*fc
    the peak only improves ~-21 dB per decade of N (each doubling of N halves
    the transition band, so the skirt near the cutoff stays high) -- which is
    far worse than any tapered window at the same length."""
    for n in (51, 101, 201):
        rect = peak_stopband_db(fir.lowpass(n, FC, FS, "rect"))
        blackman = peak_stopband_db(fir.lowpass(n, FC, FS, "blackman"))
        assert blackman < rect - 20.0, \
            "N=%d: blackman %.1f dB vs rect %.1f dB" % (n, blackman, rect)


# ---------------------------------------------------------------------------
# the three frequency-response engines must agree
# ---------------------------------------------------------------------------
def test_engines_agree():
    h = fir.lowpass(101, FC, FS, "hamming")
    npts = 1024
    omegas = [2 * math.pi * k / npts for k in range(npts)]
    a = fir.freqresp_direct(h, omegas)
    b = fir.freqresp_poly(h, omegas)
    c = fir.freqresp_fft(h, npts)
    scale = max(abs(v) for v in a)
    assert max(abs(x - y) for x, y in zip(a, b)) / scale < 1e-13
    assert max(abs(x - y) for x, y in zip(a, c)) / scale < 1e-12


def test_freqresp_picks_fft_only_on_uniform_grid():
    h = [0.5, 0.5]
    uniform = [2 * math.pi * k / 64 for k in range(64)]
    a = fir.freqresp(h, uniform)
    b = fir.freqresp_fft(h, 64)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-15
    # a non-uniform grid must go through direct summation
    odd = [0.1, 0.7, 2.9]
    ref = fir.freqresp_direct(h, odd)
    got = fir.freqresp(h, odd)
    assert max(abs(x - y) for x, y in zip(got, ref)) < 1e-15


def test_poly_engine_is_horner_of_the_same_polynomial():
    """Sanity: freqresp_poly at w=0 is just the sum of the taps."""
    h = fir.lowpass(31, FC, FS, "hamming")
    assert abs(fir.freqresp_poly(h, [0.0])[0] - math.fsum(h)) < 1e-12


# ---------------------------------------------------------------------------
# other filter types
# ---------------------------------------------------------------------------
def test_highpass_rejects_dc():
    h = fir.highpass(101, FC, FS, "hamming")
    assert abs(fir.freqresp_direct(h, [0.0])[0]) < 1e-3
    assert abs(fir.freqresp_direct(h, [math.pi])[0] - 1.0) < 0.02


def test_highpass_needs_odd_taps():
    with pytest.raises(ValueError):
        fir.highpass(100, FC, FS)


def test_bandpass_passes_centre_and_rejects_outside():
    h = fir.bandpass(201, 800.0, 1500.0, FS, "hamming")
    f0 = math.sqrt(800.0 * 1500.0)
    w0 = 2 * math.pi * f0 / FS
    assert abs(fir.freqresp_direct(h, [w0])[0]) > 0.9
    w_low = 2 * math.pi * 200.0 / FS
    assert abs(fir.freqresp_direct(h, [w_low])[0]) < 0.05


# ---------------------------------------------------------------------------
# argument validation
# ---------------------------------------------------------------------------
def test_lowpass_rejects_bad_cutoff():
    with pytest.raises(ValueError):
        fir.lowpass(51, 0.0, FS)
    with pytest.raises(ValueError):
        fir.lowpass(51, FS / 2.0, FS)
    with pytest.raises(ValueError):
        fir.lowpass(51, 5000.0, FS)


def test_lowpass_rejects_zero_taps():
    with pytest.raises(ValueError):
        fir.lowpass(0, FC, FS)


def test_bandpass_rejects_inverted_band():
    with pytest.raises(ValueError):
        fir.bandpass(101, 1500.0, 800.0, FS)


# ---------------------------------------------------------------------------
# metrics bundle
# ---------------------------------------------------------------------------
def test_analyze_reports_expected_keys():
    h = fir.lowpass(51, FC, FS, "hamming")
    m = fir.analyze(h, FS, FC)
    for k in ("n_taps", "order", "dc_gain", "nyquist_gain", "minus3db_hz",
              "minus6db_hz", "passband_ripple_db", "stopband_db"):
        assert k in m
    assert m["n_taps"] == 51
    assert m["order"] == 50
    assert abs(m["dc_gain"] - 1.0) < 1e-12


def test_kaiser_length_estimate_is_enough():
    for atten, trans in ((60.0, 250.0), (80.0, 400.0)):
        n = fir.kaiser_length(atten, trans, FS)
        beta = fir.kaiser_beta(atten)
        h = fir.lowpass(n, FC, FS, "kaiser", beta=beta)
        sb = peak_stopband_db(h, from_hz=FC + trans)
        assert sb <= -atten + 3.0, "A=%.0f got %.1f dB" % (atten, sb)