"""verify_fir.py -- cross-check dsp.fir against scipy.signal.

    python tools/verify_fir.py

Gates enforced here (these become the README table):
  * Hamming, N=51, fc=1000, fs=8000  -> stopband <= -55 dB
  * Blackman, N=51, fc=1000, fs=8000 -> stopband <= -70 dB
  * taps match scipy.signal.firwin to 1e-12
  * the three frequency-response engines agree with scipy.signal.freqz
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np
from scipy import signal as ss

from dsp import fir

FS = 8000.0
FC = 1000.0

FAILS = []
CHECKS = 0


def check(name, value, limit, unit="", cmp="<="):
    global CHECKS
    CHECKS += 1
    if cmp == "<=":
        ok = value <= limit
    elif cmp == ">=":
        ok = value >= limit
    else:
        raise ValueError(cmp)
    print("  %-52s %10.2f%s  %s %.0f%s  %s"
          % (name, value, unit, cmp, limit, unit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, value, limit))
    return ok


def check_float(name, value, limit):
    global CHECKS
    CHECKS += 1
    ok = value <= limit
    print("  %-52s %10.3e  <= %.0e  %s" % (name, value, limit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, value, limit))


def stopband_db(h, fs=FS, from_hz=None, npts=1 << 15):
    """Peak stopband level from from_hz to Nyquist, by dense freqz."""
    w, H = ss.freqz(h, worN=npts, fs=fs)
    db = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
    mask = w >= (1.5 * FC if from_hz is None else from_hz)
    return float(db[mask].max())


def main():
    print("== environment ==")
    print("  python %s / numpy %s / scipy %s" % (sys.version.split()[0], np.__version__, ss.__name__ and __import__("scipy").__version__))

    print("\n== 1. window functions vs scipy.signal.windows ==")
    n = 65
    for name, ref in (
        ("rect", ss.windows.boxcar(n)),
        ("hann", ss.windows.hann(n, sym=True)),
        ("hamming", ss.windows.hamming(n, sym=True)),
        ("blackman", ss.windows.blackman(n, sym=True)),
        ("kaiser", ss.windows.kaiser(n, 6.0, sym=True)),
    ):
        got = np.array(fir.window(name, n, beta=6.0, periodic=False))
        check_float("window %-9s n=%d" % (name, n), float(np.max(np.abs(got - ref))), 1e-15)

    # periodic form must match scipy sym=False
    for name, ref in (
        ("hann", ss.windows.hann(n, sym=False)),
        ("hamming", ss.windows.hamming(n, sym=False)),
        ("blackman", ss.windows.blackman(n, sym=False)),
    ):
        got = np.array(fir.window(name, n, periodic=True))
        check_float("window %-9s periodic (sym=False)" % name,
                    float(np.max(np.abs(got - ref))), 1e-15)

    # Kaiser beta table
    for A in (40.0, 53.0, 55.0, 60.0, 70.0, 80.0, 90.0, 100.0):
        got = fir.kaiser_beta(A)
        ref = float(ss.kaiser_beta(A))
        check_float("kaiser_beta A=%5.1f (beta=%.4f)" % (A, got), abs(got - ref), 1e-12)

    print("\n== 2. impulse responses vs scipy.signal.firwin ==")
    for win in ("rect", "hann", "hamming", "blackman"):
        for n_taps in (17, 51, 101, 501):
            h = fir.lowpass(n_taps, FC, FS, win)
            ref = ss.firwin(n_taps, FC, window=win.replace("rect", "boxcar"), fs=FS)
            check_float("firwin %-8s N=%-4d" % (win, n_taps),
                        float(np.max(np.abs(np.array(h) - ref))), 1e-12)

    # Kaiser needs an explicit beta on both sides
    for beta in (3.0, 5.0, 8.0):
        h = fir.lowpass(101, FC, FS, "kaiser", beta=beta, normalize=False)
        ref = ss.firwin(101, FC, window=("kaiser", beta), fs=FS)
        # scipy normalises unless scale=False; compare raw sinc*window shape
        ref_raw = ss.firwin(101, FC, window=("kaiser", beta), fs=FS, scale=False)
        check_float("firwin kaiser beta=%.1f (raw)" % beta,
                    float(np.max(np.abs(np.array(h) - ref_raw))), 1e-12)
        check_float("firwin kaiser beta=%.1f (scaled)" % beta,
                    float(np.max(np.abs(np.array(h) / np.sum(h) - ref))), 1e-12)

    print("\n== 3. the two acceptance gates ==")
    h_ham = fir.lowpass(51, FC, FS, "hamming")
    sb = stopband_db(h_ham)
    check("hamming  N=51 stopband peak", -sb, 55.0, " dB", ">=")

    h_blk = fir.lowpass(51, FC, FS, "blackman")
    sb = stopband_db(h_blk)
    check("blackman N=51 stopband peak", -sb, 70.0, " dB", ">=")

    print("\n  window sweep, fc=1000 fs=8000, stopband measured from 1500 Hz:")
    print("  %-10s %6s %10s %14s %12s" % ("window", "N", "stop dB", "transition Hz", "-6dB Hz"))
    for win in ("rect", "hann", "hamming", "blackman"):
        for n_taps in (21, 51, 101, 201):
            h = fir.lowpass(n_taps, FC, FS, win)
            m = fir.analyze(h, FS, FC)
            sb = stopband_db(h)
            print("  %-10s %6d %10.2f %14.1f %12.1f"
                  % (win, n_taps, sb,
                     _transition_hz(h), m["minus6db_hz"]))

    print("\n== 4. the three frequency-response engines agree ==")
    h = fir.lowpass(101, FC, FS, "hamming")
    omegas = [2 * np.pi * k / 4096 for k in range(4096)]
    H_direct = np.array(fir.freqresp_direct(h, omegas))
    H_poly = np.array(fir.freqresp_poly(h, omegas))
    H_fft = np.array(fir.freqresp_fft(h, 4096))
    w_ref, H_ref = ss.freqz(h, worN=omegas)
    scale = np.max(np.abs(H_ref))

    # Tolerance is 1e-12, not 1e-14: scipy's own freqz uses an FFT path whose
    # rounding on 101 taps already sits at the 5e-14 level.  Anything below
    # 1e-12 relative means "same filter", which is the actual claim.
    check_float("direct vs scipy freqz", float(np.max(np.abs(H_direct - H_ref))) / scale, 1e-12)
    check_float("poly   vs scipy freqz", float(np.max(np.abs(H_poly - H_ref))) / scale, 1e-12)
    check_float("fft    vs scipy freqz", float(np.max(np.abs(H_fft - H_ref))) / scale, 1e-12)
    check_float("direct vs poly", float(np.max(np.abs(H_direct - H_poly))) / scale, 1e-14)

    print("\n== 5. group delay of a linear-phase FIR is flat at (N-1)/2 ==")
    for n_taps in (31, 51, 101):
        h = fir.lowpass(n_taps, FC, FS, "blackman")
        gd = np.array(fir.group_delay(h, npts=256))
        target = (n_taps - 1) / 2.0
        # skip bands where |H| is so small the phase is numerically meaningless
        H = np.array(fir.freqresp(h, npts=256))
        mask = np.abs(H) > 0.05 * np.max(np.abs(H))
        dev = float(np.max(np.abs(gd[mask] - target)))
        check_float("group delay N=%-4d flat at %.1f" % (n_taps, target), dev, 1e-3)

    print("\n== 6. highpass / bandpass sanity ==")
    hp = fir.highpass(101, FC, FS, "hamming")
    w, H = ss.freqz(hp, worN=8192, fs=FS)
    db = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
    check("highpass H(pi) gain", float(np.abs(H[-1])), 1.001, "", "<=")
    check("highpass stop at DC", -float(np.max(db[w <= FC / 4])), 50.0, " dB", ">=")

    bp = fir.bandpass(201, 800.0, 1500.0, FS, "hamming")
    w, H = ss.freqz(bp, worN=16384, fs=FS)
    mag = np.abs(H)
    centre = np.argmin(np.abs(w - 1100.0))
    check("bandpass centre gain at 1100 Hz", float(mag[centre]), 0.98, "", ">=")
    check("bandpass rejection at 200 Hz", -float(20 * np.log10(mag[np.argmin(np.abs(w - 200.0))])),
          40.0, " dB", ">=")

    print("\n== 7. Kaiser length estimator lands inside the spec ==")
    for atten, trans in ((60.0, 200.0), (80.0, 300.0)):
        n_est = fir.kaiser_length(atten, trans, FS)
        beta = fir.kaiser_beta(atten)
        h = fir.lowpass(n_est, FC, FS, "kaiser", beta=beta)
        sb = stopband_db(h, from_hz=FC + trans)
        check("kaiser A=%.0f trans=%.0f (N=%d) stop" % (atten, trans, n_est), -sb, atten, " dB", ">=")

    print("\n== summary ==")
    if FAILS:
        print("  %d/%d checks FAILED" % (len(FAILS), CHECKS))
        for name, v, lim in FAILS:
            print("    - %s  %.4g vs %.4g" % (name, v, lim))
        return 1
    print("  %d/%d checks passed" % (CHECKS, CHECKS))
    return 0


def _transition_hz(h, fs=FS, npts=1 << 15, lo_db=-1.0, hi_db=-40.0):
    """Transition width: where |H| passes -1 dB until it first reaches -40 dB.

    This is the number that actually separates the windows: a rectangular
    window is narrow but leaks, Blackman is wide but clean, and the width
    scales as 1/N for every one of them.
    """
    w, H = ss.freqz(h, worN=npts, fs=fs)
    db = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
    i_lo = np.argmax(db <= lo_db)
    rest = np.where(db[i_lo:] <= hi_db)[0]
    if len(rest) == 0:
        return float("nan")
    return float(w[i_lo + rest[0]] - w[i_lo])


if __name__ == "__main__":
    sys.exit(main())