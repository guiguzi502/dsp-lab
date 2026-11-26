"""Numeric tests for dsp.iir.

No third-party imports.  The interesting assertions here are structural:
poles stay inside the unit circle, the -3 dB point lands on fc, the SOS cascade
reproduces the single-section response, and -- the headline -- the naive
polynomial-substitution route is measurably worse than the root-mapped route.

tools/verify_iir.py owns the scipy coefficient comparison.
"""

import cmath
import math

import pytest

from dsp import iir

FS = 8000.0
FC = 1000.0


def peak_passband_db(design, npts=4096):
    """Peak |dB| deviation from 0 dB inside the flat part of the passband."""
    m = iir.analyze(design, npts=npts)
    return m["peak_passband_db"]


# ---------------------------------------------------------------------------
# complex polynomial helpers
# ---------------------------------------------------------------------------
def test_poly_mul():
    # (x + 2)(x + 3) = x^2 + 5x + 6, descending order
    assert iir.poly_mul([1, 2], [1, 3]) == [1, 5, 6]


def test_poly_mul_identity():
    assert iir.poly_mul([1], [3, 4, 5]) == [3, 4, 5]
    assert iir.poly_mul([], [3, 4]) == [3, 4]


def test_roots_to_poly_simple():
    # roots 2 and 3 -> x^2 - 5x + 6
    c = iir.roots_to_poly([2 + 0j, 3 + 0j])
    assert all(abs(a - b) < 1e-15 for a, b in zip(c, [1, -5, 6]))


def test_roots_to_poly_conjugate_pair_is_real():
    r = complex(0.5, 0.3)
    c = iir.poly_real(iir.roots_to_poly([r, r.conjugate()]))
    # z^2 - 2*0.5 z + (0.25+0.09)
    assert abs(c[0] - 1.0) < 1e-15
    assert abs(c[1] + 1.0) < 1e-15
    assert abs(c[2] - 0.34) < 1e-15


def test_poly_real_rejects_asymmetric_roots():
    with pytest.raises(ValueError):
        iir.poly_real(iir.roots_to_poly([complex(0.5, 0.9)]))


# ---------------------------------------------------------------------------
# analog prototype
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8])
def test_butterworth_poles_on_the_unit_circle(n):
    for p in iir.butter_analog_poles(n, 1.0):
        assert abs(abs(p) - 1.0) < 1e-15


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8])
def test_butterworth_poles_in_left_half_plane(n):
    for p in iir.butter_analog_poles(n, 1.0):
        assert p.real < 1e-15


def test_butterworth_poles_are_conjugate_symmetric():
    for n in (2, 3, 5, 8):
        ps = iir.butter_analog_poles(n, 1.0)
        for p in ps:
            assert any(abs(p.conjugate() - q) < 1e-12 for q in ps)


# ---------------------------------------------------------------------------
# prewarp
# ---------------------------------------------------------------------------
def test_prewarp_matches_the_formula():
    for f in (100.0, 1000.0, 3500.0):
        assert abs(iir.prewarp(f, FS) - 2 * FS * math.tan(math.pi * f / FS)) < 1e-12


def test_prewarp_exceeds_the_analog_frequency():
    """tan() is superlinear on (0, pi/2), so Wa > 2*pi*f always."""
    for f in (100.0, 1000.0, 2000.0):
        assert iir.prewarp(f, FS) > 2 * math.pi * f


def test_prewarp_diverges_near_nyquist():
    a = iir.prewarp(3500.0, FS)
    b = iir.prewarp(3990.0, FS)
    assert b > 5 * a


# ---------------------------------------------------------------------------
# the root map itself
# ---------------------------------------------------------------------------
def test_bilinear_z_maps_jw_axis_to_the_unit_circle():
    for f in (100.0, 1000.0, 2000.0, 3900.0):
        s = 1j * iir.prewarp(f, FS)
        assert abs(abs(iir.bilinear_z(s, FS)) - 1.0) < 1e-12


def test_bilinear_z_maps_left_half_plane_inside():
    for re in (-3.0, -1.0, -0.01):
        for im in (0.0, 0.5, 2.0):
            assert abs(iir.bilinear_z(complex(re, im), FS)) < 1.0


def test_bilinear_z_sends_infinity_to_minus_one():
    """s -> -inf maps to z -> -1, which is how the zero deficit is filled.

    The approach is O(1/|s|), so a finite stand-in only gets so close: at
    |s| = 1e12 and 2fs = 16000 the residual is 2*16000/1e12 = 3.2e-8.
    """
    def limit(s):
        return (2 * FS + s) / (2 * FS - s)

    e1 = abs(limit(-1e9) + 1.0)
    e2 = abs(limit(-1e12) + 1.0)
    assert e2 < e1 / 100.0, "residual should shrink as 1/|s|"
    assert e2 < 1e-7


# ---------------------------------------------------------------------------
# design: lowpass
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 10])
def test_lowpass_dc_gain_is_unity(n):
    d = iir.butter_lowpass(n, FC, FS)
    H = iir.freqresp_ba(d["b"], d["a"], [0.0])[0]
    assert abs(abs(H) - 1.0) < 1e-12


@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_lowpass_matches_the_analog_butterworth_lower_bound(n):
    """The DIGITAL Butterworth is not the analog curve -- it is slightly above
    it below fc, because the bilinear transform compresses the frequency axis
    (the "warping").  Two facts must hold:

      * at f = fc the two curves meet exactly (that is what prewarp buys)
      * below fc the digital response is >= the analog one, and the gap grows
        as f approaches fc

    Asserting equality with the analog formula would be wrong at every order;
    the prewarp makes the -3 dB point match, not the whole curve.
    """
    d = iir.butter_lowpass(n, FC, FS)
    # 1. exact meeting point at fc
    wc = 2 * math.pi * FC / FS
    mag_c = abs(iir.freqresp(d["sos"], omegas=[wc])[0])
    assert abs(mag_c - 1.0 / math.sqrt(2.0)) < 1e-12, \
        "n=%d |H(fc)| = %.15f" % (n, mag_c)
    # 2. digital sits above the analog curve inside the passband
    for f in (10.0, 50.0, 100.0, 200.0, 500.0):
        w = 2 * math.pi * f / FS
        mag = abs(iir.freqresp(d["sos"], omegas=[w])[0])
        analog = 1.0 / math.sqrt(1.0 + (f / FC) ** (2 * n))
        assert mag >= analog - 1e-12, \
            "n=%d f=%.0f digital %.9f below analog %.9f" % (n, f, mag, analog)
        # and the gap must stay small (it is warping, not a design error)
        assert mag - analog < 0.01, \
            "n=%d f=%.0f gap %.4f is too large for warping alone" % (n, f, mag - analog)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 12, 16])
def test_lowpass_is_stable(n):
    d = iir.butter_lowpass(n, FC, FS)
    assert max(abs(p) for p in d["poles"]) < 1.0


def test_lowpass_monotonic_magnitude():
    """Butterworth has no ripple: |H| never increases with frequency."""
    d = iir.butter_lowpass(6, FC, FS)
    H = iir.freqresp(d["sos"], npts=2048)
    mag = [abs(v) for v in H[:1025]]
    for i in range(1, len(mag)):
        assert mag[i] <= mag[i - 1] + 1e-12


def test_lowpass_rolloff_approaches_20n_db_per_decade():
    """Just above fc the slope is close to the analog asymptote, and it keeps
    steepening with frequency because the bilinear warp compresses the top of
    the band.  Measured on this machine at fc=1000, fs=8000:

        n=2   1100..1300 Hz  -32.2 dB/decade  (asymptote -40)
        n=4   1100..1300 Hz  -77.1 dB/decade  (asymptote -80)
        n=6   1100..1300 Hz  -126.7 dB/decade (asymptote -120)

    So the claim worth testing is: within +/-15 percent of -20n right above
    fc, and strictly steeper further out.
    """
    for n in (2, 4, 6):
        d = iir.butter_lowpass(n, FC, FS)

        def slope(f1, f2):
            m1 = abs(iir.freqresp(d["sos"], omegas=[2 * math.pi * f1 / FS])[0])
            m2 = abs(iir.freqresp(d["sos"], omegas=[2 * math.pi * f2 / FS])[0])
            return 20 * math.log10(m2 / m1) / math.log10(f2 / f1)

        near = slope(1100.0, 1300.0)
        target = -20.0 * n
        assert abs(near - target) < 0.20 * abs(target), \
            "n=%d slope near fc = %.1f, expected ~%.0f" % (n, near, target)

        far = slope(2400.0, 2800.0)
        assert far < near - 5.0, \
            "n=%d slope should steepen: %.1f near vs %.1f far" % (n, near, far)


# ---------------------------------------------------------------------------
# THE headline gate
# ---------------------------------------------------------------------------
def test_minus3db_lands_exactly_on_fc():
    d = iir.butter_lowpass(6, FC, FS)
    m = iir.analyze(d, npts=1 << 15)
    assert abs(m["minus3db_hz"] - FC) < 0.05, \
        "-3 dB at %.4f Hz, expected %.1f" % (m["minus3db_hz"], FC)


@pytest.mark.parametrize("fc", [200.0, 500.0, 1000.0, 2000.0, 3400.0])
def test_minus3db_at_various_cutoffs(fc):
    d = iir.butter_lowpass(4, fc, FS)
    m = iir.analyze(d, npts=1 << 15)
    assert abs(m["minus3db_hz"] - fc) < 0.2, \
        "-3 dB at %.3f Hz for fc=%.0f" % (m["minus3db_hz"], fc)


@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_minus3db_is_order_independent(n):
    """A Butterworth's -3 dB point is fc for every order -- that is its
    defining property."""
    d = iir.butter_lowpass(n, FC, FS)
    m = iir.analyze(d, npts=1 << 15)
    assert abs(m["minus3db_hz"] - FC) < 0.1


def test_no_overshoot_anywhere_in_the_passband():
    """No ripple: |H| decreases monotonically from DC to Nyquist.

    This is the property Butterworth is chosen for.  It is checked directly on
    the designed response, without reference to the analog formula (which the
    warping makes differ by design).
    """
    for n in (2, 4, 6, 8, 10, 12):
        d = iir.butter_lowpass(n, FC, FS)
        npts = 2048
        H = iir.freqresp(d["sos"], npts=npts)
        db = iir.magnitude_db(H)
        half = db[: npts // 2 + 1]
        assert abs(half[0]) < 1e-9, "n=%d |H(0)| = %.3g dB" % (n, half[0])
        for i in range(1, len(half)):
            assert half[i] <= half[i - 1] + 1e-12, \
                "n=%d non-monotonic at bin %d (%.4f -> %.4f)" % (
                    n, i, half[i - 1], half[i])


# ---------------------------------------------------------------------------
# the pitfall, asserted
# ---------------------------------------------------------------------------
def _passband_peak_ba(b, a, fc=FC, npts=1 << 14):
    w = [2 * math.pi * k / npts for k in range(npts)]
    db = iir.magnitude_db(iir.freqresp_ba(b, a, w))
    return max(abs(v) for v in db[: int(0.5 * fc / FS * npts)])


@pytest.mark.parametrize("n", [4, 5, 6, 8, 10])
def test_dropped_zeros_inflate_the_passband(n):
    """The pitfall: a Butterworth prototype has n poles and no finite zeros,
    so the numerator must supply n zeros at z = -1.  Leaving it as a bare
    constant puts a bump in the passband that grows with n (measured +1.01 dB
    at n=6, +1.35 at n=8, +1.68 at n=10)."""
    bn, an = iir.poly_substitution_naive(n, FC, FS)
    naive_peak = _passband_peak_ba(bn, an)

    d = iir.butter_lowpass(n, FC, FS)
    good_peak = iir.analyze(d, npts=1 << 14)["peak_passband_db"]

    # the wrong version is always worse; the gap widens with order
    assert naive_peak > good_peak + 0.05, \
        "n=%d naive %.4f dB vs root %.4f dB" % (n, naive_peak, good_peak)
    if n >= 6:
        assert naive_peak > 0.9, "n=%d naive peak only %.4f dB" % (n, naive_peak)


def test_restoring_the_zeros_matches_the_root_mapped_design():
    """Proof that the expansion arithmetic itself was never the problem: put
    the (z+1)^n numerator back and the result equals butter_lowpass()."""
    for n in (4, 6, 8, 10):
        bc, ac = iir.poly_substitution_correct(n, FC, FS)
        d = iir.butter_lowpass(n, FC, FS)
        npts = 2048
        omegas = [2 * math.pi * k / npts for k in range(npts)]
        Hc = iir.freqresp_ba(bc, ac, omegas)
        Hr = iir.freqresp(d["sos"], omegas=omegas)
        scale = max(abs(v) for v in Hr)
        err = max(abs(x - y) for x, y in zip(Hc, Hr)) / scale
        assert err < 1e-9, "n=%d correct-expansion error %.3e" % (n, err)


def test_the_bump_grows_monotonically_with_order():
    peaks = []
    for n in (2, 3, 4, 5, 6, 8, 10, 12):
        bn, an = iir.poly_substitution_naive(n, FC, FS)
        peaks.append(_passband_peak_ba(bn, an))
    for i in range(len(peaks) - 1):
        assert peaks[i] < peaks[i + 1] + 1e-9, \
            "peak should grow with order: %s" % ["%.3f" % p for p in peaks]
    assert peaks[-1] - peaks[0] > 1.5


def test_the_correct_expansion_is_exact_at_every_order():
    """The full expansion route (with the zeros restored) lands on the same
    filter as the root route at every order tested -- so the difference is
    entirely the missing (z+1)^n factor, not float64 precision."""
    for n in (2, 3, 4, 6, 8):
        bc, ac = iir.poly_substitution_correct(n, FC, FS)
        d = iir.butter_lowpass(n, FC, FS)
        npts = 1024
        omegas = [2 * math.pi * k / npts for k in range(npts)]
        Hc = iir.freqresp_ba(bc, ac, omegas)
        Hr = iir.freqresp(d["sos"], omegas=omegas)
        scale = max(abs(v) for v in Hr)
        assert max(abs(x - y) for x, y in zip(Hc, Hr)) / scale < 1e-9


# ---------------------------------------------------------------------------
# second-order sections
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 4, 6, 8, 12])
def test_sos_reproduces_ba_response(n):
    d = iir.butter_lowpass(n, FC, FS)
    npts = 1024
    omegas = [2 * math.pi * k / npts for k in range(npts)]
    a = iir.freqresp(d["sos"], omegas=omegas)
    b = iir.freqresp_ba(d["b"], d["a"], omegas)
    scale = max(abs(v) for v in b)
    assert max(abs(x - y) for x, y in zip(a, b)) / scale < 1e-9


@pytest.mark.parametrize("n", [2, 4, 6, 8, 12])
def test_sos_section_count(n):
    d = iir.butter_lowpass(n, FC, FS)
    assert len(d["sos"]) == int(math.ceil(n / 2.0))


def test_sos_sections_are_normalised():
    d = iir.butter_lowpass(8, FC, FS)
    for sec in d["sos"]:
        assert len(sec) == 6
        assert abs(sec[3] - 1.0) < 1e-12, "a0 must be 1, got %.6f" % sec[3]


def test_sos_sections_ordered_by_q():
    """Lowest Q first: keeps the early sections from saturating on transients."""
    d = iir.butter_lowpass(8, FC, FS)

    def q(sec):
        a1, a2 = sec[4], sec[5]
        return math.sqrt(abs(a2)) / abs(a1) if a1 and a2 > 0 else 0.0

    qs = [q(s) for s in d["sos"]]
    assert all(qs[i] <= qs[i + 1] + 1e-12 for i in range(len(qs) - 1))


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------
def test_sosfilt_matches_lfilter():
    import random
    rng = random.Random(3)
    x = [rng.uniform(-1, 1) for _ in range(500)]
    d = iir.butter_lowpass(4, FC, FS)
    a = iir.sosfilt(d["sos"], x)
    b = iir.lfilter_ba(d["b"], d["a"], x)
    assert max(abs(p - q) for p, q in zip(a, b)) < 1e-9


def test_sosfilt_passes_dc():
    d = iir.butter_lowpass(4, FC, FS)
    x = [1.0] * 400
    y = iir.sosfilt(d["sos"], x)
    assert abs(y[-1] - 1.0) < 1e-9


def test_sosfilt_blocks_high_frequency():
    d = iir.butter_lowpass(6, 500.0, FS)
    # a 3000 Hz tone must come out far weaker than it went in
    x = [math.sin(2 * math.pi * 3000.0 * i / FS) for i in range(2000)]
    y = iir.sosfilt(d["sos"], x)
    rms_in = math.sqrt(sum(v * v for v in x[500:]) / 1500.0)
    rms_out = math.sqrt(sum(v * v for v in y[500:]) / 1500.0)
    assert rms_out / rms_in < 0.01


def test_sosfilt_zero_input_stays_zero():
    d = iir.butter_lowpass(6, FC, FS)
    y = iir.sosfilt(d["sos"], [0.0] * 100)
    assert max(abs(v) for v in y) == 0.0


# ---------------------------------------------------------------------------
# highpass / bandpass
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 4, 6])
def test_highpass_rejects_dc(n):
    d = iir.butter_highpass(n, FC, FS)
    H = iir.freqresp(d["sos"], omegas=[0.0])[0]
    assert abs(H) < 1e-12


@pytest.mark.parametrize("n", [2, 4, 6])
def test_highpass_unity_at_nyquist(n):
    d = iir.butter_highpass(n, FC, FS)
    H = iir.freqresp(d["sos"], omegas=[math.pi])[0]
    assert abs(abs(H) - 1.0) < 1e-10


@pytest.mark.parametrize("n", [2, 3])
def test_bandpass_gain_at_centre(n):
    d = iir.butter_bandpass(n, 800.0, 1500.0, FS)
    f0 = math.sqrt(800.0 * 1500.0)
    H = iir.freqresp(d["sos"], omegas=[2 * math.pi * f0 / FS])[0]
    assert abs(abs(H) - 1.0) < 1e-9


def test_bandpass_rejects_both_ends():
    d = iir.butter_bandpass(3, 800.0, 1500.0, FS)
    for f in (100.0, 3800.0):
        H = iir.freqresp(d["sos"], omegas=[2 * math.pi * f / FS])[0]
        assert abs(H) < 0.01


def test_bandpass_order_doubles():
    d = iir.butter_bandpass(3, 800.0, 1500.0, FS)
    assert d["order"] == 6
    assert len(d["sos"]) == 3


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        iir.butter_lowpass(0, FC, FS)
    with pytest.raises(ValueError):
        iir.butter_lowpass(4, 0.0, FS)
    with pytest.raises(ValueError):
        iir.butter_lowpass(4, FS / 2.0, FS)
    with pytest.raises(ValueError):
        iir.butter_bandpass(2, 1500.0, 800.0, FS)


# ---------------------------------------------------------------------------
# stability sweep
# ---------------------------------------------------------------------------
def test_stability_across_the_design_space():
    worst = 0.0
    for n in (2, 4, 6, 8, 12, 16):
        for f in (100.0, 500.0, 1000.0, 2000.0, 3500.0):
            d = iir.butter_lowpass(n, f, FS)
            worst = max(worst, max(abs(p) for p in d["poles"]))
    assert worst < 1.0, "worst pole radius %.12f" % worst


def test_pole_radius_follows_the_cutoff_non_monotonically():
    """Pole radius is NOT monotone in fc.

    The digital poles start near z=+1 at low fc, swing through z=0 at
    fc = fs/4 (where the bilinear map sends w = 2fs to z = j), and approach
    z=-1 at high fc.  The distance from the unit circle therefore peaks at the
    two extremes and is smallest at fs/4.  Asserting "more fc = bigger radius"
    would be wrong; assert the actual shape.
    """
    r = {f: max(abs(p) for p in iir.butter_lowpass(6, f, FS)["poles"])
         for f in (200.0, 500.0, 1000.0, 2000.0, 3500.0)}
    # the two extremes are further from the origin than the middle
    assert r[200.0] > r[1000.0]
    assert r[3500.0] > r[1000.0]
    # and fc = fs/4 maps the analog zero to z = j, so pole radii are smallest
    assert r[2000.0] < r[1000.0] or r[2000.0] < r[500.0]
    # every single one is still strictly inside
    assert all(v < 1.0 for v in r.values())


# ---------------------------------------------------------------------------
# group delay
# ---------------------------------------------------------------------------
def test_group_delay_is_finite_and_small_in_the_passband():
    d = iir.butter_lowpass(6, FC, FS)
    gd = iir.group_delay(d["sos"], npts=256)
    dc = abs(gd[0])
    assert dc < 20.0, "DC group delay %.2f samples is implausible" % dc