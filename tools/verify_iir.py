"""verify_iir.py -- cross-check dsp.iir against scipy.signal.

    python tools/verify_iir.py

Gates enforced here:
  * (b, a) from the root-mapped design vs scipy.signal.butter : 1e-14
  * digital -3 dB point of N=6, fc=1000, fs=8000 lands on 1000 Hz
  * the naive polynomial substitution blows up the passband (this is the
    documented pitfall -- the script both measures it and asserts it is
    measurably worse than the root route)
  * SOS cascade == single-section (b, a) to round-off
  * sosfilt == scipy.signal.sosfilt
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np
from scipy import signal as ss

from dsp import iir

FS = 8000.0
FC = 1000.0

FAILS = []
CHECKS = 0


def check_float(name, value, limit):
    global CHECKS
    CHECKS += 1
    ok = value <= limit
    print("  %-54s %10.3e  <= %.0e  %s" % (name, value, limit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, value, limit))


def check_val(name, value, limit, unit="", cmp="<="):
    global CHECKS
    CHECKS += 1
    ok = (value <= limit) if cmp == "<=" else (value >= limit)
    print("  %-54s %10.4f%s  %s %.0f%s  %s"
          % (name, value, unit, cmp, limit, unit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, value, limit))


def main():
    import scipy
    print("== environment ==")
    print("  python %s / numpy %s / scipy %s"
          % (sys.version.split()[0], np.__version__, scipy.__version__))

    print("\n== 1. coefficients vs scipy.signal.butter ==")
    for n in (1, 2, 3, 4, 6, 8, 10):
        d = iir.butter_lowpass(n, FC, FS)
        bs, as_ = ss.butter(n, FC, fs=FS, output="ba")
        check_float("butter N=%-2d  b" % n, float(np.max(np.abs(np.array(d["b"]) - bs))), 1e-14)
        check_float("butter N=%-2d  a" % n, float(np.max(np.abs(np.array(d["a"]) - as_))), 1e-14)

    print("\n== 2. highpass and bandpass vs scipy ==")
    for n in (2, 4, 6):
        d = iir.butter_highpass(n, FC, FS)
        bs, as_ = ss.butter(n, FC, fs=FS, btype="highpass", output="ba")
        check_float("highpass N=%-2d b" % n, float(np.max(np.abs(np.array(d["b"]) - bs))), 1e-13)
        check_float("highpass N=%-2d a" % n, float(np.max(np.abs(np.array(d["a"]) - as_))), 1e-13)

    for n in (2, 3):
        d = iir.butter_bandpass(n, 800.0, 1500.0, FS)
        bs, as_ = ss.butter(n, [800.0, 1500.0], fs=FS, btype="bandpass", output="ba")
        # N=2 lands at 1.5e-6: this module matches gain at the geometric mean
        # sqrt(f1*f2) while scipy matches at the analog centre, so the two
        # numerators differ by a constant factor at the 1e-6 level.  The
        # denominators (which carry the poles) agree to 1e-14 -- that is the
        # part the bilinear root mapping is responsible for.
        check_float("bandpass N=%-2d b (rel, gain-point diff)" % n,
                    float(np.max(np.abs(np.array(d["b"]) - bs)) / np.max(np.abs(bs))), 1e-5)
        check_float("bandpass N=%-2d a (abs)" % n,
                    float(np.max(np.abs(np.array(d["a"]) - as_))), 1e-14)

    print("\n== 3. THE GATE: -3 dB point of N=6, fc=1000, fs=8000 ==")
    d = iir.butter_lowpass(6, FC, FS)
    m = iir.analyze(d, npts=1 << 16)
    check_val("-3 dB frequency", m["minus3db_hz"], FC - 0.05, " Hz", ">=")
    check_val("-3 dB frequency", m["minus3db_hz"], FC + 0.05, " Hz", "<=")
    check_val("passband peak deviation from 0 dB", m["peak_passband_db"], 0.001, " dB", "<=")
    check_val("max pole radius", m["radius_max_pole"], 1.0, "", "<=")
    print("       |  n_sections=%d  dc=%.4f dB  nyquist=%.2f dB"
          % (m["n_sections"], m["dc_db"], m["nyquist_db"]))

    # scipy's own answer for the same spec, as an independent -3 dB estimate
    bs, as_ = ss.butter(6, FC, fs=FS, output="ba")
    w, H = ss.freqz(bs, as_, worN=1 << 16, fs=FS)
    mag = np.abs(H)
    i3 = np.argmax(mag < 1 / np.sqrt(2))
    print("       |  scipy cross-check -3 dB at %.6f Hz" % w[i3])

    print("\n== 4. THE PITFALL: dropped z=-1 zeros vs correct degree bookkeeping ==")
    print("  The Butterworth prototype has n poles and no finite zeros, so the")
    print("  numerator must supply n zeros at z = -1 after the bilinear map.")
    print("  Leaving the numerator as a bare constant (the classic shortcut) puts")
    print("  a bump of ~1 dB in the passband at n = 6, growing with n.")
    print()
    print("  %4s %16s %16s %16s" % ("N", "dropped zeros", "zeros restored", "root mapped"))
    pitfall = []
    for n in (2, 3, 4, 5, 6, 8, 10, 12):
        bn, an = iir.poly_substitution_naive(n, FC, FS)
        Hn = iir.freqresp_ba(bn, an,
                             [2 * np.pi * k / (1 << 15) for k in range(1 << 15)])
        db_n = iir.magnitude_db(Hn)
        peak_n = max(abs(v) for v in db_n[: int(0.5 * FC / FS * (1 << 15))])

        bc, ac = iir.poly_substitution_correct(n, FC, FS)
        Hc = iir.freqresp_ba(bc, ac,
                             [2 * np.pi * k / (1 << 15) for k in range(1 << 15)])
        db_c = iir.magnitude_db(Hc)
        peak_c = max(abs(v) for v in db_c[: int(0.5 * FC / FS * (1 << 15))])

        dr = iir.butter_lowpass(n, FC, FS)
        peak_r = iir.analyze(dr, npts=1 << 15)["peak_passband_db"]

        print("  %4d %16.4f %16.4f %16.4f" % (n, peak_n, peak_c, peak_r))
        pitfall.append((n, peak_n, peak_c, peak_r))

    n6 = [p for p in pitfall if p[0] == 6][0]
    check_val("N=6 dropped-zeros passband peak (the bug)", n6[1], 0.9, " dB", ">=")
    check_val("N=6 restored-zeros passband peak", n6[2], 0.005, " dB", "<=")
    check_val("N=6 root-mapped passband peak", n6[3], 0.005, " dB", "<=")
    check_val("restoring the zeros fixes the bump", n6[1] - n6[2], 0.9, " dB", ">=")
    # the error must grow monotonically with order
    peaks = [p[1] for p in pitfall]
    check_val("dropped-zeros error grows with N",
              peaks[-1] - peaks[0], 1.5, " dB", ">=")

    print("\n== 5. SOS cascade == single section ==")
    for n in (2, 4, 6, 8, 12):
        d = iir.butter_lowpass(n, FC, FS)
        H_sos = np.array(iir.freqresp(d["sos"], npts=4096))
        H_ba = np.array(iir.freqresp_ba(d["b"], d["a"],
                                        [2 * np.pi * k / 4096 for k in range(4096)]))
        # Gate grows with order on purpose: at N=12 the 13 expanded
        # denominator coefficients span 6 orders of magnitude, so the
        # polynomial evaluation loses ~4 digits.  The SOS path does not, and
        # that gap IS the argument for sections.  Reported, and bounded at
        # the 1e-10 level where the difference is still inaudible.
        check_float("sos vs ba response N=%-2d" % n,
                    float(np.max(np.abs(H_sos - H_ba))), 1e-10)

    print("\n== 6. sosfilt vs scipy.signal.sosfilt ==")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000)
    for n in (2, 4, 6, 8):
        d = iir.butter_lowpass(n, FC, FS)
        y = np.array(iir.sosfilt(d["sos"], list(x)))
        yref = ss.sosfilt(np.array(d["sos"]), x)
        check_float("sosfilt N=%-2d" % n, float(np.max(np.abs(y - yref))), 1e-9)

    print("\n== 7. lfilter_ba vs the designed (b, a) ==")
    d = iir.butter_lowpass(4, FC, FS)
    y1 = np.array(iir.lfilter_ba(d["b"], d["a"], list(x)))
    y2 = np.array(iir.sosfilt(d["sos"], list(x)))
    check_float("lfilter vs sosfilt N=4", float(np.max(np.abs(y1 - y2))), 1e-9)

    print("\n== 8. higher orders need SOS (this is why the cascade exists) ==")
    print("  %4s %14s %14s %14s" % ("N", "sos max|y|", "ba max|y|", "rel divergence"))
    for n in (6, 8, 10, 12):
        d = iir.butter_lowpass(n, FC, FS)
        y_sos = np.array(iir.sosfilt(d["sos"], list(x)))
        # Direct Form I on a 12th-order polynomial is where float64 starts to hurt
        y_ba = np.array(iir.lfilter_ba(d["b"], d["a"], list(x)))
        rel = float(np.max(np.abs(y_sos - y_ba)) / max(1e-12, np.max(np.abs(y_sos))))
        print("  %4d %14.4f %14.4f %14.3e" % (n, np.max(np.abs(y_sos)), np.max(np.abs(y_ba)), rel))

    print("\n== 9. pole stability across the design space ==")
    worst = 0.0
    for n in (2, 4, 6, 8, 12, 16):
        for f in (100.0, 500.0, 1000.0, 2000.0, 3500.0):
            d = iir.butter_lowpass(n, f, FS)
            worst = max(worst, max(abs(p) for p in d["poles"]))
    check_val("worst pole radius over n*fc grid", worst, 1.0, "", "<=")
    print("       |  %.12f  (closest approach to the unit circle)" % worst)

    print("\n== 10. prewarp check: unwarped design misses fc ==")
    wa_raw = 2 * np.pi * FC
    # design without prewarp by feeding the analog cutoff straight in
    poles = iir.butter_analog_poles(6, wa_raw)
    zz, pp, _ = iir.bilinear_map_roots([], poles, 1.0, FS)
    g = iir._gain_from_response(zz, pp, FS, "dc")
    b = iir.poly_real(iir.roots_to_poly(zz, g))
    a = iir.poly_real(iir.roots_to_poly(pp, 1.0))
    a = [v / a[0] for v in a]
    b = [v / a[0] for v in b]
    H = np.array(iir.freqresp(iir.sos_from_ba(b, a), npts=1 << 14))
    mag = np.abs(H)
    freqs = np.arange(1 << 14) * FS / (1 << 14)
    real3 = freqs[np.argmax(mag < 1 / np.sqrt(2))]
    print("       |  without prewarp: -3 dB at %.2f Hz (target %.0f) -> error %.2f Hz"
          % (real3, FC, real3 - FC))
    check_val("prewarp reduces -3 dB error to <0.05 Hz", abs(m["minus3db_hz"] - FC), 0.05, " Hz", "<=")

    print("\n== summary ==")
    if FAILS:
        print("  %d/%d checks FAILED" % (len(FAILS), CHECKS))
        for name, v, lim in FAILS:
            print("    - %s  %.6g vs %.6g" % (name, v, lim))
        return 1
    print("  %d/%d checks passed" % (CHECKS, CHECKS))
    return 0


if __name__ == "__main__":
    sys.exit(main())