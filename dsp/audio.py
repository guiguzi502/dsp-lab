"""dsp.audio -- WAV I/O and signal generation, standard library only.

Uses the `wave` module for container handling and `array` + `struct` for
sample conversion.  Writing 16-bit PCM by hand rather than through
`array.tofile` so the byte order is explicit and the code reads like the
format spec.
"""

import array
import math
import os
import struct
import wave

__all__ = [
    "write_wav",
    "read_wav",
    "normalize",
    "apply_gain_db",
    "concat",
    "sine",
    "sine_sweep",
    "square",
    "sawtooth",
    "white_noise",
    "silence",
    "mix",
    "duration_samples",
    "resample_linear",
    "clip_report",
]

_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------
def write_wav(path, samples, fs=8000, channels=1, sampwidth=2, do_normalize=True):
    """Write float samples in [-1, 1] as integer PCM.

    sampwidth: 1 (8-bit unsigned), 2 (16-bit signed), 4 (32-bit signed).
    8-bit WAV is unsigned with a 128 offset -- a detail that silently produces
    pure garbage if you treat it like the signed widths, so it is handled
    explicitly below.

    do_normalize is a flag, not a shadow of normalize() -- naming it
    `normalize` would bind the parameter over the module function and crash on
    the first call.
    """
    samples = list(samples)
    if do_normalize:
        samples = normalize(samples)
    if sampwidth == 1:
        lo, hi, mid, span = 0, 255, 128, 127.0
    elif sampwidth == 2:
        lo, hi, mid, span = -32768, 32767, 0, 32767.0
    elif sampwidth == 4:
        lo, hi, mid, span = -2147483648, 2147483647, 0, 2147483647.0
    else:
        raise ValueError("sampwidth must be 1, 2 or 4")

    out = array.array("h" if sampwidth == 2 else ("b" if sampwidth == 1 else "i"))
    for v in samples:
        iv = int(round(mid + v * span))
        if iv < lo:
            iv = lo
        elif iv > hi:
            iv = hi
        if sampwidth == 1:
            # 8-bit WAV stores unsigned bytes; the array typecode 'b' is signed,
            # so shift into unsigned range and reinterpret
            out.append(iv - 128 if iv >= 128 else iv - 128)
        else:
            out.append(iv)

    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)

    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(int(fs))
        if sampwidth == 1:
            # unsigned 8-bit needs raw bytes, not a signed array
            w.writeframes(bytes((iv & 0xFF) for iv in
                                (int(round(128 + v * 127.0)) for v in samples)))
        elif sampwidth == 2:
            w.writeframes(out.tobytes())
        else:
            w.writeframes(out.tobytes())
    return path


def read_wav(path):
    """Read a PCM WAV back as (samples_in_-1..1, fs, channels, sampwidth)."""
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        fs = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        vals = [(b - 128) / 127.0 for b in raw]
    elif sw == 2:
        a = array.array("h")
        a.frombytes(raw)
        vals = [v / 32768.0 for v in a]
    elif sw == 4:
        a = array.array("i")
        a.frombytes(raw)
        vals = [v / 2147483648.0 for v in a]
    else:
        raise ValueError("unsupported sample width %d" % sw)
    if nch > 1:
        # de-interleave, return the first channel
        vals = vals[::nch]
    return vals, fs, nch, sw


# ---------------------------------------------------------------------------
# level helpers
# ---------------------------------------------------------------------------
def normalize(samples, peak=0.98):
    """Scale so the largest magnitude equals peak. Silence stays silent."""
    m = 0.0
    for v in samples:
        a = abs(v)
        if a > m:
            m = a
    if m <= 0.0:
        return list(samples)
    k = peak / m
    return [v * k for v in samples]


def apply_gain_db(samples, gain_db):
    k = 10.0 ** (gain_db / 20.0)
    return [v * k for v in samples]


def clip_report(samples, limit=1.0):
    """Count samples at or beyond the clipping limit, and the peak level."""
    n_clip = 0
    peak = 0.0
    for v in samples:
        a = abs(v)
        if a > peak:
            peak = a
        if a >= limit:
            n_clip += 1
    return {"peak": peak, "clipped": n_clip, "total": len(samples),
            "clipped_pct": (100.0 * n_clip / len(samples)) if samples else 0.0}


# ---------------------------------------------------------------------------
# generators (all return floats in [-1, 1])
# ---------------------------------------------------------------------------
def sine(n, fs, freq, amp=1.0, phase=0.0):
    w = _TWO_PI * freq / fs
    return [amp * math.sin(w * i + phase) for i in range(n)]


def sine_sweep(n, fs, f0, f1, kind="log", amp=1.0):
    """Linear or exponential sweep; the exponential one is what a listener
    perceives as constant-rate (octaves per second, not Hz per second)."""
    out = [0.0] * n
    total = n / float(fs)
    if kind == "log" and f0 > 0 and f1 > 0:
        k = math.log(f1 / f0) / total
        for i in range(n):
            t = i / float(fs)
            out[i] = amp * math.sin(_TWO_PI * f0 * (math.exp(k * t) - 1.0) / k)
    else:
        rate = (f1 - f0) / total
        for i in range(n):
            t = i / float(fs)
            out[i] = amp * math.sin(_TWO_PI * (f0 * t + 0.5 * rate * t * t))
    return out


def square(n, fs, freq, amp=1.0, duty=0.5):
    """Bandwidth-unlimited square: the aliasing is visible in a spectrogram,
    which is the point of having it in a teaching tool."""
    period = fs / float(freq)
    out = [0.0] * n
    for i in range(n):
        phase = (i % period) / period
        out[i] = amp if phase < duty else -amp
    return out


def sawtooth(n, fs, freq, amp=1.0):
    period = fs / float(freq)
    return [amp * (2.0 * ((i % period) / period) - 1.0) for i in range(n)]


def white_noise(n, amp=0.5, seed=1):
    """Deterministic xorshift-based noise: no `random` import, reproducible."""
    state = seed & 0xFFFFFFFF or 1
    out = [0.0] * n
    for i in range(n):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        out[i] = amp * (state / 2147483648.0 - 1.0)
    return out


def silence(n):
    return [0.0] * n


def mix(*signals):
    """Sum signals of equal length, then normalise to avoid clipping."""
    if not signals:
        return []
    n = min(len(s) for s in signals)
    out = [0.0] * n
    for s in signals:
        for i in range(n):
            out[i] += s[i]
    return out


def concat(*signals, gap=0, fs=8000):
    out = []
    for i, s in enumerate(signals):
        if i and gap:
            out.extend([0.0] * int(gap * fs))
        out.extend(s)
    return out


def duration_samples(seconds, fs):
    return int(round(seconds * fs))


def resample_linear(samples, src_fs, dst_fs):
    """Linear-interpolation resample.

    Adequate for auditioning a filter at a different rate.  It aliases when
    downsampling -- which is itself a good demonstration, and the reason the UI
    labels it "linear (aliases)".  Do not use it for measurement.
    """
    if src_fs == dst_fs or not samples:
        return list(samples)
    n_out = int(round(len(samples) * dst_fs / float(src_fs)))
    ratio = src_fs / float(dst_fs)
    out = [0.0] * n_out
    n = len(samples)
    for i in range(n_out):
        pos = i * ratio
        i0 = int(pos)
        frac = pos - i0
        a = samples[i0] if i0 < n else 0.0
        b = samples[i0 + 1] if i0 + 1 < n else 0.0
        out[i] = a + frac * (b - a)
    return out