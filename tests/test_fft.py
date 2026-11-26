"""Numeric tests for dsp.fft.

These run on the runtime interpreter with no third-party imports: every
reference value is either the O(n^2) DFT from the same package (an independent
implementation) or a closed-form identity that must hold exactly.  The numpy
cross-check lives in tools/verify_fft.py, not here, so `pytest tests/` works on
a bare Python install.
"""

import cmath
import math
import random

import pytest

from dsp import fft as F


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sig(n, seed=0, real=False):
    rng = random.Random(seed)
    if real:
        return [rng.uniform(-1, 1) for _ in range(n)]
    return [rng.uniform(-1, 1) + 1j * rng.uniform(-1, 1) for _ in range(n)]


def max_abs_err(a, b):
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def rel_err(a, b):
    den = max((abs(y) for y in b), default=0.0)
    num = max_abs_err(a, b)
    return num / den if den else num


# ---------------------------------------------------------------------------
# structural helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 1000, 1024, 4093])
def test_is_pow2(n):
    expected = n in (1, 2, 4, 8, 1024)
    assert F.is_pow2(n) is expected


@pytest.mark.parametrize("n,expected", [(1, 1), (2, 2), (3, 4), (5, 8),
                                        (1024, 1024), (1025, 2048),
                                        (16384, 16384), (16385, 32768)])
def test_next_pow2(n, expected):
    assert F.next_pow2(n) == expected


def test_next_smooth_is_at_least_n_and_5_smooth():
    for n in range(1, 500):
        m = F.next_smooth(n)
        assert m >= n
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        assert r == 1, "%d is not 5-smooth" % m


# ---------------------------------------------------------------------------
# correctness against the naive DFT
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32, 64, 128])
def test_fft_matches_naive_dft(n):
    x = sig(n, seed=n)
    assert rel_err(F.fft(x), F.dft_naive(x)) < 1e-12


@pytest.mark.parametrize("n", [1, 2, 4, 8, 32, 64, 128, 256])
def test_recursive_matches_naive_dft(n):
    x = sig(n, seed=n + 100)
    assert rel_err(F.fft_recursive(x), F.dft_naive(x)) < 1e-12


@pytest.mark.parametrize("n", [8, 32, 128, 512])
def test_iterative_equals_recursive(n):
    x = sig(n, seed=n + 200)
    assert rel_err(F.fft(x), F.fft_recursive(x)) < 1e-12


@pytest.mark.parametrize("n", [8, 64, 256])
def test_twiddle_table_variant_matches(n):
    x = sig(n, seed=n + 300)
    assert rel_err(F.fft_radix2_twiddle_table(x), F.dft_naive(x)) < 1e-12


# ---------------------------------------------------------------------------
# closed-form identities -- no reference implementation needed
# ---------------------------------------------------------------------------
def test_impulse_has_flat_spectrum():
    x = [0.0] * 64
    x[0] = 1.0
    X = F.fft(x)
    assert max_abs_err(X, [1.0 + 0j] * 64) < 1e-14


def test_dc_lands_only_in_bin_zero():
    n = 128
    X = F.fft([1.0] * n)
    assert abs(X[0] - n) < 1e-12
    assert max(abs(v) for v in X[1:]) < 1e-12


def test_single_bin_sinusoid_is_exact():
    """A sine at exactly k bins puts all energy in bins +/-k, nothing elsewhere."""
    n, k = 256, 37
    x = [math.cos(2 * math.pi * k * i / n) for i in range(n)]
    X = F.fft(x)
    expect = [0j] * n
    expect[k] = n / 2.0
    expect[n - k] = n / 2.0
    assert max_abs_err(X, expect) < 1e-10


def test_linearity():
    a = sig(64, seed=1)
    b = sig(64, seed=2)
    lhs = F.fft([3.0 * a[i] + 2.0 * b[i] for i in range(64)])
    fa, fb = F.fft(a), F.fft(b)
    rhs = [3.0 * fa[i] + 2.0 * fb[i] for i in range(64)]
    assert rel_err(lhs, rhs) < 1e-12


def test_parseval():
    """sum|x|^2 == (1/n) sum|X|^2."""
    x = sig(512, seed=7)
    X = F.fft(x)
    e_t = sum(abs(v) ** 2 for v in x)
    e_f = sum(abs(v) ** 2 for v in X) / len(X)
    assert abs(e_t - e_f) / e_t < 1e-12


def test_conjugate_symmetry_for_real_input():
    x = sig(128, seed=11, real=True)
    X = F.fft(x)
    n = len(X)
    for k in range(1, n // 2):
        assert abs(X[k] - X[n - k].conjugate()) < 1e-10


def test_shift_theorem():
    """Circular shift by m multiplies bin k by exp(-2j pi k m / n)."""
    n, m = 64, 7
    x = sig(n, seed=13)
    shifted = x[-m:] + x[:-m]
    X, Xs = F.fft(x), F.fft(shifted)
    for k in range(n):
        factor = cmath.exp(-2j * math.pi * k * m / n)
        assert abs(Xs[k] - X[k] * factor) < 1e-10


# ---------------------------------------------------------------------------
# inverse
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [8, 64, 1024, 2048])
def test_ifft_round_trip(n):
    x = sig(n, seed=n + 400)
    assert rel_err(F.ifft(F.fft(x)), x) < 1e-12


def test_ifft_of_impulse_is_constant():
    X = [0j] * 32
    X[0] = 32.0
    back = F.ifft(X)
    assert max_abs_err(back, [1.0 + 0j] * 32) < 1e-14


def test_ifft_matches_naive_inverse():
    X = sig(32, seed=17)
    assert rel_err(F.ifft(X), F.dft_naive(X, inverse=True)) < 1e-12


# ---------------------------------------------------------------------------
# arbitrary lengths
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [3, 5, 6, 7, 9, 12, 15, 17, 31, 60, 100, 255, 1000])
def test_bluestein_matches_naive(n):
    x = sig(n, seed=n + 500)
    assert rel_err(F.bluestein(x), F.dft_naive(x)) < 1e-11


@pytest.mark.parametrize("n", [6, 12, 100, 1000])
def test_fft_any_dispatches_correctly(n):
    x = sig(n, seed=n + 600)
    ref = F.dft_naive(x)
    assert rel_err(F.fft_any(x, "auto"), ref) < 1e-11
    assert rel_err(F.fft_any(x, "bluestein"), ref) < 1e-11
    assert rel_err(F.fft_any(x, "dft"), ref) < 1e-11


def test_zero_pad_round_trip():
    """Zero padding must be exactly invertible in the time domain."""
    x = sig(100, seed=21)
    m = F.next_pow2(100)
    padded = list(x) + [0j] * (m - 100)
    back = F.ifft(F.fft_any(x, "zero"))
    assert rel_err(back, padded) < 1e-12


def test_zero_pad_stride_identity():
    """When n | m the padded spectrum contains the original bins exactly."""
    x = sig(64, seed=23)
    m = 256
    X_orig = F.fft(x)
    X_pad = F.fft(list(x) + [0j] * (m - 64))
    stride = m // 64
    for k in range(64):
        assert abs(X_pad[k * stride] - X_orig[k]) < 1e-10


# ---------------------------------------------------------------------------
# error handling
# ---------------------------------------------------------------------------
def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        F.fft([1.0, 2.0, 3.0])


def test_fft_recursive_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        F.fft_recursive([1.0, 2.0, 3.0])


def test_empty_input():
    assert F.fft([]) == []
    assert F.ifft([]) == []
    assert F.fft_any([]) == []
    assert F.bluestein([]) == []


def test_single_sample():
    assert F.fft([3.0]) == [3.0 + 0j]
    assert F.ifft([3.0]) == [3.0 + 0j]


# ---------------------------------------------------------------------------
# helpers used by the UI
# ---------------------------------------------------------------------------
def test_fftfreq_ordering():
    f = F.fftfreq(8)
    assert f[:5] == [0.0, 0.125, 0.25, 0.375, -0.5]
    assert f[5:] == [-0.375, -0.25, -0.125]


def test_rfftfreq_matches_fftfreq_positive_half():
    d = 1.0 / 8000.0
    for n in (16, 64, 100):
        a = F.rfftfreq(n, d)
        b = F.fftfreq(n, d)
        # rfftfreq covers 0..fs/2.  For odd n, fftfreq's positive half stops at
        # (n-1)/2 d, one bin short of Nyquist, so the lengths differ by design.
        assert len(a) == n // 2 + 1
        assert max_abs_err(a[:-1], b[:len(a) - 1]) < 1e-15
        # the final rfft bin is always the Nyquist frequency
        assert abs(a[-1] - 0.5 / d) < 1e-12


def test_rfft_magnitude_length():
    for n in (8, 64, 100):
        mag = F.rfft_magnitude(sig(n, seed=n, real=True))
        assert len(mag) == n // 2 + 1


# ---------------------------------------------------------------------------
# the acceptance case, kept in the fast suite at reduced size
# ---------------------------------------------------------------------------
def test_medium_size_agrees_with_naive_on_a_slice():
    """16384 against the O(n^2) DFT would take minutes; check a 1024-point
    window of the same machinery against the naive transform instead, and let
    tools/verify_fft.py own the full 16384 numpy comparison."""
    n = 1024
    x = sig(n, seed=16384)
    assert rel_err(F.fft(x), F.dft_naive(x)) < 1e-12