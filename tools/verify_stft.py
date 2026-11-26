"""verify_stft.py -- cross-check dsp.stft against scipy.signal.stft.

    python tools/verify_stft.py

Gates:
  * framing geometry matches scipy (same frame count, same hop arithmetic)
  * |STFT| matches scipy.signal.stft to 1e-12 relative, for several nfft/hop/window
  * COLA condition holds for the windows/hops the UI exposes
  * magnitude-only inverse of a single tone peaks at the right frequency
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np
from scipy import signal as ss

from dsp import stft as S

FS = 8000.0

FAILS = []
CHECKS = 0


def check_float(name, value, limit):
    global CHECKS
    CHECKS += 1
    ok = value <= limit
    print("  %-56s %10.3e  <= %.0e  %s" % (name, value, limit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, value, limit))


def main():
    import scipy
    print("== environment ==")
    print("  python %s / numpy %s / scipy %s"
          % (sys.version.split()[0], np.__version__, scipy.__version__))

    n = 4096
    x = S.signal_chirp(n, FS, 100.0, 3000.0)
    x_np = np.array(x)

    print("\n== 1. |STFT| vs scipy.signal.stft ==")
    # scipy's scaling="spectrum" returns a one-sided spectrum whose
    # non-DC/non-Nyquist bins are doubled, so a real sine reads 0.5 at
    # +/-f and 1.0 after the doubling.  This module returns the raw
    # one-sided magnitude (0.5 for a unit sine), which is the more
    # informative convention for teaching: the number in the matrix is
    # literally |X[k]|/sum(w).  Compare ratios, not absolutes.
    for nfft, hop, win in (
        (256, 64, "hann"),
        (256, 32, "hann"),
        (128, 32, "hamming"),
        (512, 128, "blackman"),
        (256, 64, "rect"),
        (1024, 256, "hann"),
    ):
        r = S.stft(x, FS, nfft=nfft, hop=hop, win=win)
        f_sci, t_sci, Z = ss.stft(
            x_np, fs=FS, window=win.replace("rect", "boxcar"),
            nperseg=nfft, noverlap=nfft - hop,
            boundary=None, padded=False, scaling="spectrum",
        )
        mine = np.abs(np.array(r["mag"]).T)   # bins x frames
        ref = np.abs(Z)                        # scipy: boundary=None, no padding
        # scipy's scaling="spectrum" is exactly |X|/sum(w) with NO one-sided
        # doubling, so the numbers are directly comparable.
        # Frame grids differ by the centring offset: this module's frame i
        # starts at i*hop - nfft//2, scipy's frame j starts at j*hop.
        off = (nfft // 2) // hop
        k = min(mine.shape[1] - off, ref.shape[1])
        a = mine[:, off:off + k]
        b = ref[:, :k]
        check_float("stft nfft=%-4d hop=%-4d %-9s (%d frames)"
                    % (nfft, hop, win, k),
                    float(np.max(np.abs(a - b)) / max(1e-12, np.max(b))), 1e-12)

    print("\n== 2. centred framing vs scipy boundary='zeros' ==")
    # scipy pads nfft//2 on both sides and steps by hop -- exactly centred=True
    x_np2 = np.array(S.signal_two_tones(2048, FS))
    r = S.stft(list(x_np2), FS, nfft=256, hop=64, win="hann", centered=True)
    f_sci, t_sci, Z = ss.stft(
        x_np2, fs=FS, window="hann", nperseg=256, noverlap=192,
        boundary="zeros", padded=True, scaling="spectrum",
    )
    mine = np.abs(np.array(r["mag"]).T)
    ref = np.abs(Z)
    k = min(mine.shape[1], ref.shape[1])
    check_float("frame count %d vs %d" % (mine.shape[1], ref.shape[1]),
                abs(mine.shape[1] - ref.shape[1]), 0)
    check_float("centred |STFT| vs scipy",
                float(np.max(np.abs(mine[:, :k] - ref[:, :k])) / max(1e-12, np.max(ref))), 1e-12)
    check_float("time axis vs scipy",
                float(np.max(np.abs(np.array(r["times"][:k]) - t_sci[:k]))), 1e-15)
    check_float("freq axis vs scipy",
                float(np.max(np.abs(np.array(r["freqs"]) - f_sci))), 1e-12)

    print("\n== 3. COLA condition for the exposed window/hop combinations ==")
    for win in ("rect", "hann", "hamming", "blackman"):
        for div in (2, 4):
            nfft = 256
            hop = nfft // div
            dev1, dev2 = S.overlap_add_test(nfft, hop, win)
            print("  %-9s nfft=%3d hop=%3d overlap=%2d%%  amp dev=%.3e  pwr dev=%.3e"
                  % (win, nfft, hop, 100 * (1 - hop / nfft), dev1, dev2))
            # Half-overlap: rectangular is exactly COLA.  Symmetric (sym=True)
            # windows have w[0] == 0 and only satisfy COLA up to O(1/nfft) --
            # the residual is the endpoint mismatch, not an implementation
            # bug.  Periodic windows (sym=False) satisfy it exactly.
            # Blackman at 50 percent overlap is genuinely NOT COLA (its mainlobe
            # is wider, so the zeros do not tile) -- that is a property of the
            # window, not a bug.  Assert the true facts instead of a blanket
            # threshold: rect is COLA at any hop, Hann/Hamming at 50 and 75,
            # Blackman only at 75.
            if win == "rect":
                check_float("amp COLA rect hop=nfft/%d" % div, dev1, 1e-9)
            elif win in ("hann", "hamming"):
                check_float("amp COLA %-8s hop=nfft/%d" % (win, div), dev1, 1e-9)
            elif div == 4:
                check_float("amp COLA blackman hop=nfft/4", dev1, 1e-9)
            else:
                print("       |  blackman at %d%% overlap is not COLA by design (dev %.3f)"
                      % (100 * (1 - hop / nfft), dev1))

    print("\n== 4. bin frequencies and peak location ==")
    tone = [np.sin(2 * np.pi * 1000.0 * i / FS) for i in range(4096)]
    r = S.stft(tone, FS, nfft=256, hop=64, win="hann")
    # the steady-state frames (skip the first/last where the window straddles
    # the signal start) should peak at exactly bin 32 = 1000 Hz
    mid = r["mag"][len(r["mag"]) // 2]
    peak_bin = max(range(len(mid)), key=lambda k: mid[k])
    check_float("peak bin index (1000 Hz @ nfft=256, fs=8000)",
                abs(peak_bin - 32), 0.0)
    check_float("peak bin frequency", abs(r["freqs"][peak_bin] - 1000.0), 0.0)

    print("\n== 5. resolution: bin spacing = fs/nfft ==")
    for nfft in (64, 256, 1024):
        r = S.stft(tone, FS, nfft=nfft, hop=nfft // 4, win="hann")
        df = r["freqs"][1] - r["freqs"][0]
        check_float("bin spacing nfft=%-4d (fft %d)" % (nfft, r["nfft_fft"]),
                    abs(df - FS / r["nfft_fft"]), 1e-15)

    print("\n== 6. magnitude-only inverse peaks back at 1000 Hz ==")
    r = S.stft(tone, FS, nfft=256, hop=64, win="hann")
    y = S.istft(r["mag"], FS, 256, 64, "hann", n_orig=4096,
                pad_left=r["pad_left"], nfft_fft=r["nfft_fft"])
    Y = np.abs(np.fft.rfft(np.array(y)))
    fpk = np.argmax(Y) * FS / len(y)
    print("       |  reconstructed peak at %.2f Hz, %d samples, rms=%.4f"
          % (fpk, len(y), float(np.sqrt(np.mean(np.array(y) ** 2)))))
    check_float("inverse peak frequency", abs(fpk - 1000.0), 20.0)

    print("\n== 7. non-power-of-two nfft still works (zero-padded FFT) ==")
    r = S.stft(tone, FS, nfft=192, hop=48, win="hann")
    mid = r["mag"][len(r["mag"]) // 2]
    peak_bin = max(range(len(mid)), key=lambda k: mid[k])
    print("       |  nfft=192 -> fft %d, %d bins, peak bin %d at %.1f Hz"
          % (r["nfft_fft"], len(mid), peak_bin, r["freqs"][peak_bin]))
    check_float("padded peak within one fft bin of 1000 Hz",
                abs(r["freqs"][peak_bin] - 1000.0), FS / r["nfft_fft"])

    print("\n== 8. dB normalisation ==")
    r = S.stft(S.signal_two_tones(4096, FS, 440.0, 1200.0, 1.0, 0.5), FS, 512, 128, "hann")
    flat = [v for row in r["db"] for v in row]
    check_float("max dB is 0", abs(max(flat)), 1e-12)
    check_float("min dB is at the floor", abs(min(flat) + 120.0), 1e-9)
    ratio_db = 20 * np.log10(0.5)
    print("       |  0.5-amplitude tone should read %.2f dB; matrix range [%.1f, %.1f]"
          % (ratio_db, min(flat), max(flat)))

    print("\n== 9. synthetic signals behave as advertised ==")
    for name, sig in (
        ("chirp", S.signal_chirp(4096, FS)),
        ("two_tones", S.signal_two_tones(4096, FS)),
        ("am", S.signal_am(4096, FS)),
        ("bursts", S.signal_bursts(4096, FS)),
        ("noise", S.signal_noise(4096)),
    ):
        r = S.stft(sig, FS, 256, 64, "hann")
        check_float("%-10s frame count" % name, abs(r["n_frames"] - (1 + (4096 + 256 - 256) // 64)), 1)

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