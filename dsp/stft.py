"""dsp.stft -- short-time Fourier transform, standard library only.

Pipeline, one step per function so the UI can show any of them:

    frame()      -> overlapping slices of the signal
    window       -> taper each frame (dsp.fir.window is reused)
    fft          -> dsp.fft on each frame
    stft()       -> magnitude matrix + frame times + bin frequencies
    istft()      -> overlap-add reconstruction (verifies the analysis)

Conventions (stated so tests can pin them):
  * frame length nfft is padded/truncated to a power of two for the FFT
  * hop defaults to nfft // 4 (75 percent overlap)
  * the first frame is centred at t = 0 by padding the signal with
    nfft // 2 zeros on both sides ("centered=True"), matching scipy.signal.stft
  * magnitude is |X| with no 1/nfft scaling; use power_db() for plots
"""

import math

from . import fft as _fft
from . import fir as _fir

__all__ = [
    "frame",
    "power_db",
    "stft",
    "istft",
    "stft_matrix",
    "spectrogram_data",
    "frame_times",
    "bin_freqs",
    "overlap_add_test",
]

_TWO_PI = 2.0 * math.pi


def frame(x, nfft, hop, centered=True, pad_value=0.0):
    """Split x into overlapping frames of length nfft, advancing by hop.

    Returns (frames, n_pad) where n_pad is how many zeros were added to the
    left, so istft can undo the centring exactly.
    """
    if nfft < 1:
        raise ValueError("nfft must be >= 1")
    if hop < 1:
        raise ValueError("hop must be >= 1")
    x = list(x)
    pad_left = nfft // 2 if centered else 0
    if centered:
        x = [pad_value] * pad_left + x + [pad_value] * pad_left
    n = len(x)
    if n < nfft:
        x = x + [pad_value] * (nfft - n)
        n = nfft
    n_frames = 1 + (n - nfft) // hop
    frames = []
    for i in range(n_frames):
        start = i * hop
        frames.append(x[start:start + nfft])
    return frames, pad_left


def frame_times(n_frames, hop, fs, nfft=None, centered=True):
    """Time of each frame's centre, in seconds."""
    offset = (nfft // 2 if (centered and nfft is not None) else 0)
    return [(i * hop) / fs for i in range(n_frames)]


def bin_freqs(nfft, fs):
    """Frequency of each one-sided bin, 0 .. fs/2."""
    return [k * fs / nfft for k in range(nfft // 2 + 1)]


def power_db(mag, floor=-120.0, ref=None):
    """10*log10(|X|^2) normalised so the strongest bin is 0 dB.

    Normalising by the peak is the convention spectrogram displays use, and it
    makes the colour map independent of signal amplitude -- which matters when
    you are comparing a quiet sine against a loud one.
    """
    peak = ref
    if peak is None:
        peak = 0.0
        for row in mag:
            for v in row:
                if v > peak:
                    peak = v
    if peak <= 0:
        return [[floor for _ in row] for row in mag]
    out = []
    for row in mag:
        r = []
        for v in row:
            if v <= 0:
                r.append(floor)
            else:
                db = 20.0 * math.log10(v / peak)
                r.append(db if db > floor else floor)
        out.append(r)
    return out


def stft(x, fs, nfft=256, hop=None, win="hann", centered=True, onesided=True):
    """Short-time Fourier transform.

    Returns a dict:
        mag       : list of frames, each a list of |X[k]| for k = 0..nfft/2
        db        : the same matrix in dB relative to the global peak
        times     : frame centre times in seconds
        freqs     : bin centre frequencies in Hz
        nfft, hop, win, fs, n_frames
        frames    : the raw windowed frames (kept for the UI's frame view)
    """
    hop = hop if hop is not None else max(1, nfft // 4)
    w = _fir.window(win, nfft)

    # The frame stays nfft long; only the FFT is zero-padded to a power of two.
    # Bin spacing therefore follows nfft_fft, NOT nfft -- getting this wrong
    # shifts every frequency label (a 1000 Hz tone would appear at 1333 Hz).
    nfft_fft = _fft.next_pow2(nfft)

    frames, pad_left = frame(x, nfft, hop, centered=centered)
    mag = []
    raw = []
    for fr in frames:
        wf = [fr[i] * w[i] for i in range(nfft)]
        raw.append(wf)
        X = _fft.fft(wf + [0j] * (nfft_fft - nfft))
        m = len(X)
        half = m // 2
        if onesided:
            mag.append([abs(X[k]) for k in range(half + 1)])
        else:
            mag.append([abs(v) for v in X])

    n_bins = len(mag[0]) if mag else 0
    if onesided:
        freqs = [k * fs / nfft_fft for k in range(n_bins)]
    else:
        freqs = _fft.fftfreq(nfft_fft, 1.0 / fs)
    # window coherent gain: divide the magnitude by sum(w) so a full-scale
    # sine reads 1.0 regardless of window type.  This is scipy's
    # scaling="spectrum" convention.
    cg = math.fsum(w)
    if cg != 0:
        mag = [[v / cg for v in row] for row in mag]

    return {
        "mag": mag,
        "db": power_db(mag),
        "times": frame_times(len(frames), hop, fs, nfft, centered),
        "freqs": freqs,
        "nfft": nfft,
        "nfft_fft": nfft_fft,
        "hop": hop,
        "win": win,
        "fs": fs,
        "n_frames": len(frames),
        "frames": raw,
        "pad_left": pad_left,
        "n_bins": n_bins,
        "coherent_gain": cg,
    }


def stft_matrix(x, fs, nfft=256, hop=None, win="hann", centered=True):
    """Transposed view: mag[bin][frame], which is what the heatmap wants."""
    r = stft(x, fs, nfft, hop, win, centered)
    n_bins = r["n_bins"]
    cols = []
    for b in range(n_bins):
        cols.append([r["mag"][f][b] for f in range(r["n_frames"])])
    return cols


def istft(mag, fs, nfft, hop, win="hann", n_orig=None, pad_left=0, nfft_fft=None):
    """Overlap-add reconstruction from a one-sided magnitude matrix.

    This is a *magnitude-only* inverse, so the result is not the original
    signal -- it is what you get by pretending every bin has zero phase.
    That is deliberate: it is the cleanest way to show what the STFT throws
    away (phase), and the UI's "resynthesise" button uses it.

    Divides by sum(w^2) (WOLA weighting), which is why the COLA discussion
    above distinguishes amplitude COLA from power COLA.

    If you want exact reconstruction, keep the complex STFT instead and add
    the frames back with the same window (Griffin-Lim's first step).
    """
    w = _fir.window(win, nfft)
    cg = math.fsum(w)
    nfft_fft = nfft_fft if nfft_fft is not None else _fft.next_pow2(nfft)
    # the analysis divided by sum(w); undo that so the amplitude scale matches
    scale = cg if cg != 0 else 1.0

    n_frames = len(mag)
    total = nfft + hop * (n_frames - 1)
    out = [0.0] * total
    wsum = [0.0] * total
    for fi in range(n_frames):
        half = nfft_fft // 2
        X = [0j] * nfft_fft
        row = mag[fi]
        for k in range(min(len(row), half + 1)):
            v = row[k] * scale
            X[k] = complex(v, 0.0)
            if k != 0 and k != half:
                X[nfft_fft - k] = complex(v, 0.0)
        fr = _fft.ifft(X)
        start = fi * hop
        # if the FFT was zero-padded, only the first nfft samples are meaningful
        for i in range(nfft):
            out[start + i] += fr[i].real * w[i]
            wsum[start + i] += w[i] * w[i]
    for i in range(total):
        if wsum[i] > 1e-12:
            out[i] /= wsum[i]
    if n_orig is not None:
        out = out[pad_left:pad_left + n_orig]
    return out


def overlap_add_test(nfft=256, hop=64, win="hann"):
    """Check the COLA condition for a window + hop pair.

    Two different conditions, and conflating them is a classic bug:

      * amplitude COLA: sum_m w[n - m*hop] == const.  Required for
        overlap-ADD synthesis: it is what makes the sum of frames reproduce
        the signal.  Hann at 50 percent overlap and rectangular at any hop
        satisfy it.
      * power COLA: sum_m w[n - m*hop]^2 == const.  Required for
        weighted overlap-add (WOLA) and for the magnitude-only inverse used
        by istft(), which divides by sum(w^2).

    Returns (dev_amplitude, dev_power).  A deviation below 1e-9 counts as
    satisfied.  Note that Hann at 75 percent overlap satisfies NEITHER
    exactly -- 75 percent is the usual analysis setting because it gives
    good time resolution, not because it reconstructs perfectly.  Use 50
    percent (nfft//2) when you want exact COLA.
    """
    w = _fir.window(win, nfft)
    n_periods = max(4, (nfft * 4) // hop)
    total = nfft + hop * (n_periods - 1)

    acc1 = [0.0] * total
    acc2 = [0.0] * total
    for m in range(n_periods):
        for i in range(nfft):
            acc1[m * hop + i] += w[i]
            acc2[m * hop + i] += w[i] * w[i]

    lo = nfft
    hi = total - nfft
    if hi <= lo:
        return 0.0, 0.0

    def dev(seg):
        mean = sum(seg) / len(seg)
        if mean == 0:
            return float("inf")
        return max(abs(v - mean) for v in seg) / mean

    return dev(acc1[lo:hi]), dev(acc2[lo:hi])


def spectrogram_data(x, fs, nfft=256, hop=None, win="hann", floor=-120.0):
    """Everything the SVG heatmap needs, pre-computed.

    Returns (db_matrix_by_frame, freqs, times) with db normalised to 0 dB peak.
    """
    r = stft(x, fs, nfft=nfft, hop=hop, win=win)
    return r["db"], r["freqs"], r["times"], r["nfft_fft"]


# ---------------------------------------------------------------------------
# synthetic test signals the UI offers
# ---------------------------------------------------------------------------
def signal_chirp(n, fs, f0=100.0, f1=3000.0, kind="log"):
    """Linear or logarithmic sweep -- the classic spectrogram demo."""
    out = [0.0] * n
    t_total = n / fs
    if kind == "log" and f0 > 0 and f1 > 0:
        k = math.log(f1 / f0) / t_total
        for i in range(n):
            t = i / fs
            phase = _TWO_PI * f0 * (math.exp(k * t) - 1.0) / k
            out[i] = math.sin(phase)
    else:
        rate = (f1 - f0) / t_total
        for i in range(n):
            t = i / fs
            out[i] = math.sin(_TWO_PI * (f0 * t + 0.5 * rate * t * t))
    return out


def signal_two_tones(n, fs, f1=440.0, f2=1200.0, amp1=1.0, amp2=0.5):
    return [
        amp1 * math.sin(_TWO_PI * f1 * i / fs) + amp2 * math.sin(_TWO_PI * f2 * i / fs)
        for i in range(n)
    ]


def signal_am(n, fs, fc=1000.0, fm=5.0, depth=0.8):
    """Amplitude modulation: shows sidebands as parallel ridges."""
    return [
        (1.0 + depth * math.sin(_TWO_PI * fm * i / fs)) * math.sin(_TWO_PI * fc * i / fs)
        for i in range(n)
    ]


def signal_bursts(n, fs, f=1500.0, period=0.25, duty=0.3):
    """Gated tone: horizontal dashes in the spectrogram, good for resolution demos."""
    out = [0.0] * n
    per = int(period * fs)
    on = int(duty * per)
    for i in range(n):
        if per > 0 and (i % per) < on:
            out[i] = math.sin(_TWO_PI * f * i / fs)
    return out


def signal_noise(n, seed=1, amp=0.3):
    import random
    rng = random.Random(seed)
    return [rng.uniform(-amp, amp) for _ in range(n)]