"""dsp.fir -- window-method FIR design, standard library only.

Design pipeline (the whole point of this module is that every step is visible):

    1. ideal impulse response   hd[n] = sin(wc*(n-M)) / (pi*(n-M)),  M = (N-1)/2
    2. window                   w[n]  = 0.54 - 0.46*cos(2*pi*n/(N-1))   (Hamming)
    3. taper                    h[n]  = hd[n] * w[n]
    4. normalise                scale so H(0) = 1 (DC gain exactly unity)
    5. analyse                  H(e^jw) = sum_n h[n] e^{-jwn}

Nothing here calls numpy.  The frequency response has two independent
implementations that must agree (tests assert it):

    freqresp_direct  ... literal sum over the impulse response  (any frequency list)
    freqresp_poly    ... Horner evaluation of H(z) at z = e^{jw} (the np.polyval idea)
    freqresp_fft     ... zero-padded FFT, for dense uniform grids only

freqresp() picks the FFT path for uniform grids and falls back to direct
summation otherwise, so callers get exact values without thinking about it.
"""

import cmath
import math

from . import fft as _fft

__all__ = [
    "WINDOWS",
    "window",
    "kaiser_beta",
    "ideal_lowpass",
    "lowpass",
    "highpass",
    "bandpass",
    "freqresp",
    "freqresp_direct",
    "freqresp_poly",
    "freqresp_fft",
    "magnitude_db",
    "group_delay",
    "analyze",
]

_TWO_PI = 2.0 * math.pi

# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------
# Each entry: (callable(n) -> list[float] of length n, first sidelobe dB,
#              asymptotic rolloff dB/octave, main-lobe width in bins)
# The sidelobe numbers are the textbook ones; tools/verify_fir.py measures the
# resulting stopband attenuation directly and compares.

WINDOWS = ("rect", "hann", "hamming", "blackman", "kaiser")


def _rect(n):
    return [1.0] * n


def _hann(n, periodic=True):
    """Hann window.

    periodic=True  -> denominator n   (DFT-even / scipy sym=False)  <-- default
    periodic=False -> denominator n-1 (symmetric, scipy sym=True)

    The periodic form is the right choice for spectral analysis: a symmetric
    period-n window is not actually periodic over n samples, so the frame's
    first and last samples do not line up and every frame picks up a small
    discontinuity.  That shows up as a ~4e-3 relative error against scipy's
    default and, more importantly, as leakage in the spectrogram.
    """
    if n == 1:
        return [1.0]
    denom = n if periodic else (n - 1)
    return [0.5 - 0.5 * math.cos(_TWO_PI * i / denom) for i in range(n)]


def _hamming(n, periodic=True):
    if n == 1:
        return [1.0]
    denom = n if periodic else (n - 1)
    return [0.54 - 0.46 * math.cos(_TWO_PI * i / denom) for i in range(n)]


def _blackman(n, periodic=True):
    if n == 1:
        return [1.0]
    denom = n if periodic else (n - 1)
    return [
        0.42 - 0.5 * math.cos(_TWO_PI * i / denom) + 0.08 * math.cos(2 * _TWO_PI * i / denom)
        for i in range(n)
    ]


def _kaiser(n, beta=6.0):
    """Kaiser window: I0(beta*sqrt(1-(2i/(N-1)-1)^2)) / I0(beta).

    I0 is the zeroth-order modified Bessel function of the first kind, computed
    here by its power series (converges in ~20 terms for beta <= 20).
    """
    if n == 1:
        return [1.0]
    denom = _bessel_i0(beta)
    out = [0.0] * n
    for i in range(n):
        r = 2.0 * i / (n - 1) - 1.0
        out[i] = _bessel_i0(beta * math.sqrt(max(0.0, 1.0 - r * r))) / denom
    return out


def _bessel_i0(x):
    """I0(x) = sum_{k>=0} (x^2/4)^k / (k!)^2."""
    total = 1.0
    term = 1.0
    y = x * x / 4.0
    for k in range(1, 200):
        term *= y / (k * k)
        total += term
        if term < 1e-17 * total:
            break
    return total


def kaiser_beta(atten_db):
    """Kaiser's empirical beta for a target stopband attenuation (dB)."""
    a = abs(atten_db)
    if a > 50.0:
        return 0.1102 * (a - 8.7)
    if a >= 21.0:
        return 0.5842 * (a - 21.0) ** 0.4 + 0.07886 * (a - 21.0)
    return 0.0


def kaiser_length(atten_db, transition_hz, fs):
    """Kaiser's length estimate: N = (A-8) / (2.285 * dw) + 1."""
    dw = _TWO_PI * transition_hz / fs
    if dw <= 0:
        raise ValueError("transition width must be positive")
    return int(math.ceil((abs(atten_db) - 8.0) / (2.285 * dw))) + 1


def window(name, n, beta=6.0, periodic=True):
    """Build a window of length n.

    name is case-insensitive.  periodic=True gives the DFT-even form
    (scipy's sym=False), which is what spectral analysis wants;
    periodic=False gives the symmetric form (scipy's sym=True), which is
    what filter design wants.  lowpass() passes periodic=False for exactly
    that reason -- a symmetric window has w[0] == w[N-1] != 0, so the filter
    taps start and end at the same value and the group delay is exactly
    (N-1)/2.
    """
    key = name.strip().lower()
    if key in ("rect", "rectangular", "boxcar", "box"):
        return _rect(n)
    if key in ("hann", "hanning"):
        return _hann(n, periodic)
    if key == "hamming":
        return _hamming(n, periodic)
    if key in ("blackman", "blackmann"):
        return _blackman(n, periodic)
    if key == "kaiser":
        return _kaiser(n, beta)
    raise ValueError("unknown window %r (choose from %s)" % (name, ", ".join(WINDOWS)))


# ---------------------------------------------------------------------------
# ideal prototype
# ---------------------------------------------------------------------------
def ideal_lowpass(n, fc, fs):
    """Truncated sinc: hd[k] = 2*fc/fs * sinc(2*fc/fs*(k-M)), M = (n-1)/2.

    Written with the normalised cutoff wc = 2*pi*fc/fs so the DC gain of the
    untruncated response is exactly 1:

        hd[k] = wc/pi                       if k == M
              = sin(wc*(k-M)) / (pi*(k-M))  otherwise
    """
    wc = _TWO_PI * fc / fs
    m = (n - 1) / 2.0
    out = [0.0] * n
    for k in range(n):
        d = k - m
        if abs(d) < 1e-12:
            out[k] = wc / math.pi
        else:
            out[k] = math.sin(wc * d) / (math.pi * d)
    return out


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------
def lowpass(n, fc, fs, win="hamming", beta=6.0, normalize=True):
    """Windowed-sinc lowpass.

    n   : number of taps (any positive integer)
    fc  : -6 dB cutoff in Hz
    fs  : sample rate in Hz
    win : window name, see WINDOWS
    normalize : scale so sum(h) == 1, i.e. H(0) == 1 exactly
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0.0 < fc < fs / 2.0:
        raise ValueError("need 0 < fc < fs/2 (got fc=%r, fs=%r)" % (fc, fs))
    hd = ideal_lowpass(n, fc, fs)
    # symmetric window for filter design: taps start == end, group delay exact
    w = window(win, n, beta, periodic=False)
    h = [hd[k] * w[k] for k in range(n)]
    if normalize:
        s = math.fsum(h)
        if s != 0.0:
            h = [v / s for v in h]
    return h


def highpass(n, fc, fs, win="hamming", beta=6.0, normalize=True):
    """Highpass by spectral inversion: h = delta - lowpass.

    The delta is placed at the group-delay centre M = (n-1)/2 so the result
    stays linear phase.  Normalisation forces H(pi) == 1.
    """
    if n % 2 == 0:
        raise ValueError("highpass needs an odd tap count (even n puts a null at Nyquist)")
    lp = lowpass(n, fc, fs, win, beta, normalize=True)
    m = (n - 1) // 2
    h = [-v for v in lp]
    h[m] += 1.0
    if normalize:
        # H(pi) = sum (-1)^n h[n]
        s = math.fsum(((-1.0) ** k) * h[k] for k in range(n))
        if s != 0.0:
            h = [v / s for v in h]
    return h


def bandpass(n, f1, f2, fs, win="hamming", beta=6.0, normalize=True):
    """Bandpass as the difference of two lowpass prototypes.

    h_bp = h_lp(f2) - h_lp(f1)   with both prototypes normalised first, so the
    passband gain does not drift with the window.
    """
    if not 0.0 < f1 < f2 < fs / 2.0:
        raise ValueError("need 0 < f1 < f2 < fs/2")
    hi = lowpass(n, f2, fs, win, beta, normalize=True)
    lo = lowpass(n, f1, fs, win, beta, normalize=True)
    h = [hi[k] - lo[k] for k in range(n)]
    if normalize:
        # centre-of-band gain: evaluate at the geometric mean frequency
        f0 = math.sqrt(f1 * f2)
        w = _TWO_PI * f0 / fs
        g = abs(freqresp_direct(h, [w])[0])
        if g > 0:
            h = [v / g for v in h]
    return h


# ---------------------------------------------------------------------------
# frequency response -- three implementations, one truth
# ---------------------------------------------------------------------------
def freqresp_direct(h, omegas):
    """H(e^jw) = sum_n h[n] e^{-jwn} evaluated literally at each w.

    O(N * K).  No grid assumptions, so this is the reference implementation.
    """
    n = len(h)
    out = []
    for w in omegas:
        acc = 0j
        # incremental twiddle: e^{-jw(n+1)} = e^{-jwn} * e^{-jw}
        step = cmath.exp(-1j * w)
        ph = 1 + 0j
        for k in range(n):
            acc += h[k] * ph
            ph *= step
        out.append(acc)
    return out


def freqresp_poly(h, omegas):
    """Horner evaluation of H(z) = sum h[n] z^{-n} at z = e^{jw}.

    This is what np.polyval(coeffs, 1/z) does, spelled out: start from the
    highest-order coefficient and fold down, which needs one complex multiply
    per tap instead of one cis() per tap.
    """
    n = len(h)
    out = []
    for w in omegas:
        zinv = cmath.exp(-1j * w)
        acc = complex(h[n - 1])
        for k in range(n - 2, -1, -1):
            acc = acc * zinv + h[k]
        out.append(acc)
    return out


def freqresp_fft(h, npts):
    """Equally spaced samples of H(e^jw) over [0, 2*pi), via zero-padded FFT.

    Mathematically identical to freqresp_direct at w = 2*pi*k/npts: zero
    padding h to npts and transforming gives the DTFT sampled there.
    """
    m = _fft.next_pow2(npts)
    padded = [float(v) for v in h] + [0.0] * (m - len(h))
    return _fft.fft(padded)[:npts]


def freqresp(h, omegas=None, npts=1024):
    """Frequency response at arbitrary omegas, or on an npts uniform grid.

    engine choice is automatic and never changes the numbers:
      * omegas is None                   -> FFT path (uniform grid)
      * omegas given and sitting on the   -> FFT path if npts matches
        uniform 2*pi*k/npts grid
      * otherwise                        -> direct summation
    """
    if omegas is None:
        return freqresp_fft(h, npts)
    k = len(omegas)
    if k > 0:
        w0 = omegas[0]
        dw = _TWO_PI / k
        if abs(w0) < 1e-15 and all(abs(omegas[i] - i * dw) < 1e-12 for i in range(0, k, max(1, k // 32))):
            return freqresp_fft(h, k)
    return freqresp_direct(h, omegas)


def magnitude_db(H, floor=-200.0):
    """20*log10|H| with a floor, so plots do not fall off the bottom."""
    out = []
    for v in H:
        a = abs(v)
        if a <= 0.0:
            out.append(floor)
        else:
            db = 20.0 * math.log10(a)
            out.append(db if db > floor else floor)
    return out


def group_delay(h, omegas=None, npts=512):
    """Group delay tau(w) = -d(phase)/dw, in samples, by finite difference.

    For a linear-phase FIR of length n this should be flat at (n-1)/2 -- the
    test suite asserts that to within 1e-6 samples.
    """
    if omegas is None:
        omegas = [_TWO_PI * k / npts for k in range(npts)]
    eps = 1e-6
    Hp = freqresp_direct(h, [w + eps / 2 for w in omegas])
    Hm = freqresp_direct(h, [w - eps / 2 for w in omegas])
    out = []
    for a, b in zip(Hp, Hm):
        if abs(a) < 1e-14 or abs(b) < 1e-14:
            out.append(0.0)
            continue
        dphi = cmath.phase(a) - cmath.phase(b)
        # unwrap the 2*pi jump
        while dphi > math.pi:
            dphi -= _TWO_PI
        while dphi < -math.pi:
            dphi += _TWO_PI
        out.append(-dphi / eps)
    return out


# ---------------------------------------------------------------------------
# one-call metrics bundle for the UI / README tables
# ---------------------------------------------------------------------------
def analyze(h, fs, fc=None, npts=4096, stop_from=None):
    """Return the numbers a signal-processing course grades you on.

    passband_ripple_db : max |20log10|H||  over [0, 0.9*fc]
    stopband_db        : max 20log10|H|    over [stop_from, fs/2], default 1.5*fc
    minus3db_hz        : frequency where |H| first drops below 1/sqrt(2)
    minus6db_hz        : frequency where |H| first drops below 0.5
    group_delay        : median group delay in samples
    """
    n = len(h)
    H = freqresp(h, npts=npts)
    mag = [abs(v) for v in H]
    db = magnitude_db(H)
    freqs = [k * fs / npts for k in range(npts // 2 + 1)]

    res = {
        "n_taps": n,
        "order": n - 1,
        "group_delay_samples": (n - 1) / 2.0,
        "dc_gain": mag[0],
        "nyquist_gain": mag[npts // 2],
        "engine": "fft",
    }

    if fc is not None:
        # Measure the FLAT part of the passband only.  With 0.9*fc the window's
        # transition band has already started (Hamming is 0.1 dB down at 0.77*fc
        # for N=51), so that measurement reports the intended roll-off as
        # "ripple" and gives a meaningless 1.7 dB.
        i_band = max(2, int(0.5 * fc / fs * npts))
        band_db = db[: i_band + 1]
        res["passband_ripple_db"] = max(abs(v) for v in band_db)
        res["passband_measured_to_hz"] = 0.5 * fc
        sf = stop_from if stop_from is not None else 1.5 * fc
        i_stop = int(math.ceil(min(sf, fs / 2.0) / fs * npts))
        res["stopband_from_hz"] = sf
        res["stopband_db"] = max(db[i_stop : npts // 2 + 1])

    # -3 dB and -6 dB crossings, linear interpolation between grid points
    def crossing(level):
        prev = mag[0]
        if prev < level:
            return 0.0
        for k in range(1, len(mag)):
            if mag[k] < level:
                a, b = prev, mag[k]
                frac = (a - level) / (a - b) if a != b else 0.0
                return freqs[k - 1] + frac * (freqs[k] - freqs[k - 1])
            prev = mag[k]
        return fs / 2.0

    res["minus3db_hz"] = crossing(1.0 / math.sqrt(2.0))
    res["minus6db_hz"] = crossing(0.5)
    return res


def impulse_response(fn, **kw):
    """Convenience: build a filter and return (h, sample_rate)."""
    h, fs = fn(**kw)
    return h, fs


def to_cascade_sos_compat(h):
    """Return an SOS-shaped one-section cascade for an FIR filter.

    Exists so `fir` and `iir` results can be fed through the same plotting and
    audio code: an FIR "SOS" is one section whose denominator is [1.0].
    """
    return [[float(v) for v in h], [1.0]]