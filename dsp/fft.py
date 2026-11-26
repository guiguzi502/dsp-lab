"""dsp.fft -- FFT written from scratch, standard library only.

Provides:
    fft_recursive    radix-2 decimation-in-time, recursive (teaching)
    fft              radix-2 decimation-in-time, iterative + bit reversal (production)
    ifft             inverse via the conjugate trick
    fft_any          any length: exact power-of-two, zero-pad, or Bluestein
    bluestein        chirp-z transform for arbitrary n
    dft_naive        O(n^2) reference, used by the test suite
    next_pow2        helper

Conventions: forward transform uses exp(-2j*pi*k*n/N), no 1/N scaling on the
forward transform, 1/N on the inverse, matching numpy.fft.
"""

import cmath
import math

__all__ = [
    "fft_recursive",
    "fft",
    "ifft",
    "fft_any",
    "bluestein",
    "dft_naive",
    "next_pow2",
    "is_pow2",
]

_TWO_PI = 2.0 * math.pi

# ---------------------------------------------------------------------------
# twiddle cache: building cis() tables dominates runtime for small/medium n
# ---------------------------------------------------------------------------
_TW_CACHE = {}
_TW_CACHE_MAX = 1 << 22  # stop growing past ~4M complex entries


def _twiddles(n):
    """Return [exp(-2j*pi*k/n) for k in range(n)].

    Cached, and built by folding so the trig calls stay O(log n) in practice.
    """
    tab = _TW_CACHE.get(n)
    if tab is not None:
        return tab
    if n == 1:
        tab = [1 + 0j]
    elif n == 2:
        tab = [1 + 0j, -1 + 0j]
    else:
        half = _twiddles(n // 2)
        w = cmath.exp(-2j * math.pi / n)
        tab = [0j] * n
        cur = 1 + 0j
        for k in range(n // 2):
            tab[2 * k] = half[k]        # w^(2k) = exp(-2j*pi*k/(n/2))
            tab[2 * k + 1] = cur * w    # w^(2k+1)
            cur *= w * w                # step by w^2
    if n <= _TW_CACHE_MAX:
        _TW_CACHE[n] = tab
    return tab


def is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def next_pow2(n):
    """Smallest power of two >= n (n >= 1)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# teaching implementation: recursive radix-2 DIT
# ---------------------------------------------------------------------------
def fft_recursive(x):
    """Recursive radix-2 decimation in time.

    X[k] = E[k] + w^k * O[k],  w = exp(-2j*pi/N)
    Recurrence T(n) = 2T(n/2) + O(n)  ->  O(n log n), with Python call overhead
    that makes it ~10x slower than the iterative version above n = 256.
    """
    n = len(x)
    if n == 1:
        return [complex(x[0])]
    if not is_pow2(n):
        raise ValueError("fft_recursive needs a power-of-two length, got %d" % n)
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    tw = _twiddles(n)
    out = [0j] * n
    half = n // 2
    for k in range(half):
        t = tw[k] * odd[k]
        out[k] = even[k] + t
        out[k + half] = even[k] - t
    return out


# ---------------------------------------------------------------------------
# production implementation: iterative radix-2 DIT with bit reversal
# ---------------------------------------------------------------------------
def _bit_reverse_permute(a):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def fft(x, inplace=False):
    """Iterative radix-2 DIT FFT. Input length must be a power of two."""
    n = len(x)
    if n == 0:
        return []
    if n == 1:
        return [complex(x[0])]
    if not is_pow2(n):
        raise ValueError("fft needs a power-of-two length, got %d (use fft_any)" % n)

    a = list(x) if not inplace else x
    if not any(isinstance(v, complex) for v in a):
        a = [complex(v) for v in a]
    _bit_reverse_permute(a)

    size = 2
    while size <= n:
        half = size >> 1
        # Twiddles for this stage are the size-point table; each is cached, so
        # the outer loop costs one dict lookup per stage, not one cis() per butterfly.
        tw = _twiddles(size)
        for start in range(0, n, size):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * tw[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        size <<= 1
    return a


def fft_radix2_twiddle_table(x):
    """Same as fft(), but derives every stage's twiddles from one n-table.

    Kept as a second code path because it is the shape shown in
    docs/derivation.md, and the tests cross-check both against numpy.
    """
    n = len(x)
    if n == 0:
        return []
    if not is_pow2(n):
        raise ValueError("power-of-two length required")
    a = [complex(v) for v in x]
    _bit_reverse_permute(a)
    tw = _twiddles(n)
    size = 2
    stride = n >> 1
    while size <= n:
        half = size >> 1
        for start in range(0, n, size):
            k = 0
            for j in range(start, start + half):
                w = tw[k]  # exp(-2j*pi*k/n) with k already scaled by stride
                u = a[j]
                v = a[j + half] * w
                a[j] = u + v
                a[j + half] = u - v
                k += stride
        size <<= 1
        stride >>= 1
    return a


# ---------------------------------------------------------------------------
# inverse
# ---------------------------------------------------------------------------
def ifft(X):
    """Inverse FFT via the conjugate trick.

    ifft(X) = conj(fft(conj(X))) / n
    """
    n = len(X)
    if n == 0:
        return []
    if n == 1:
        return [complex(X[0])]
    return [v.conjugate() / n for v in fft([c.conjugate() for c in X])]


# ---------------------------------------------------------------------------
# arbitrary length
# ---------------------------------------------------------------------------
def next_smooth(n):
    """Smallest 5-smooth number >= n (2^a 3^b 5^c), classic FFT-friendly size."""
    best = next_pow2(n)
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            if p < best:
                best = p
            p35 *= 3
        p5 *= 5
    return best


def dft_naive(x, inverse=False):
    """O(n^2) DFT. Reference only -- correctness over speed."""
    n = len(x)
    sign = 1.0 if inverse else -1.0
    out = [0j] * n
    for k in range(n):
        acc = 0j
        for t in range(n):
            acc += x[t] * cmath.exp(sign * _TWO_PI * 1j * ((k * t) % n) / n)
        out[k] = acc / n if inverse else acc
    return out


def bluestein(x):
    """Chirp-z (Bluestein) transform: any n, O(m log m) with m = next_pow2(2n-1).

    Uses the identity  k*n = (k^2 + n^2 - (k-n)^2) / 2  to turn the DFT kernel
    into a convolution:

        X[k] = w^{-k^2/2} * sum_n [ x[n] * w^{-n^2/2} ] * w^{(k-n)^2/2},  w = e^{-2j*pi/N}

    """
    n = len(x)
    if n == 0:
        return []
    if n == 1:
        return [complex(x[0])]
    if is_pow2(n):
        return fft(x)

    m = next_pow2(2 * n - 1)
    # chirp[k] = exp(-i*pi*k^2/n)
    chirp = [0j] * n
    for k in range(n):
        kk = (k * k) % (2 * n)          # keep the angle small for accuracy
        chirp[k] = cmath.exp(-1j * math.pi * kk / n)

    a = [0j] * m
    for k in range(n):
        a[k] = complex(x[k]) * chirp[k]

    b = [0j] * m
    b[0] = chirp[0].conjugate()
    for k in range(1, n):
        b[k] = chirp[k].conjugate()
        b[m - k] = chirp[k].conjugate()

    fa = fft(a)
    fb = fft(b)
    fc = [fa[i] * fb[i] for i in range(m)]
    conv = ifft(fc)

    return [conv[k] * chirp[k] for k in range(n)]


def fft_any(x, mode="auto"):
    """FFT for arbitrary length.

    mode:
        "auto"     power of two -> fft(); else Bluestein
        "zero"     zero-pad up to the next power of two
        "bluestein" force Bluestein
        "dft"      naive O(n^2)
    """
    n = len(x)
    if n == 0:
        return []
    if mode == "dft":
        return dft_naive(x)
    if mode == "bluestein":
        return bluestein(x)
    if mode == "zero":
        m = next_pow2(n)
        return fft(list(x) + [0j] * (m - n))
    if is_pow2(n):
        return fft(x)
    return bluestein(x)


# ---------------------------------------------------------------------------
# convenience real-input helpers
# ---------------------------------------------------------------------------
def rfft_magnitude(x, mode="auto"):
    """Magnitude spectrum of a real signal, bins 0..N/2 (inclusive)."""
    X = fft_any(x, mode)
    n = len(X)
    half = n // 2
    return [abs(X[k]) for k in range(half + 1)]


def fftfreq(n, d=1.0):
    """Bin centre frequencies, same ordering as numpy.fft.fftfreq."""
    val = 1.0 / (n * d)
    results = [0.0] * n
    half = (n - 1) // 2 + 1
    for i in range(half):
        results[i] = i * val
    for i in range(half, n):
        results[i] = (i - n) * val
    return results


def rfftfreq(n, d=1.0):
    val = 1.0 / (n * d)
    half = n // 2
    return [i * val for i in range(half + 1)]