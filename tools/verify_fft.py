"""verify_fft.py -- cross-check dsp.fft against numpy.fft.

Run with an interpreter that has numpy (verified with 3.9.13 / numpy 2.0.2):

    python tools/verify_fft.py

The library itself never imports numpy; this file is the only place it appears.
Exit code 0 means every check passed.
"""

import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np

from dsp import fft as F


def rel_err(a, b):
    """Max |a-b| / max |b| -- scale-free, stable for spectra."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    denom = np.max(np.abs(b))
    if denom == 0.0:
        return float(np.max(np.abs(a - b)))
    return float(np.max(np.abs(a - b)) / denom)


def to_np(v):
    return np.array(v, dtype=complex)


def signal(n, kind="random", seed=0):
    rng = random.Random(seed)
    if kind == "random":
        return [rng.uniform(-1, 1) + 1j * rng.uniform(-1, 1) for _ in range(n)]
    if kind == "realrandom":
        return [rng.uniform(-1, 1) for _ in range(n)]
    if kind == "sine":
        return [math_sin(2 * 3.141592653589793 * 7 * i / n) for i in range(n)]
    if kind == "impulse":
        v = [0.0] * n
        v[0] = 1.0
        return v
    if kind == "dc":
        return [1.0] * n
    raise ValueError(kind)


def math_sin(v):
    import math
    return math.sin(v)


FAILS = []
CHECKS = 0


def check(name, err, limit):
    global CHECKS
    CHECKS += 1
    ok = err <= limit
    print("  %-46s err=%.3e  limit=%.0e  %s" % (name, err, limit, "OK" if ok else "FAIL"))
    if not ok:
        FAILS.append((name, err, limit))


def main():
    print("== environment ==")
    print("  python  %s" % sys.version.split()[0])
    print("  numpy   %s" % np.__version__)
    print("  dsp at  %s" % os.path.join(ROOT, "dsp"))

    print("\n== 1. small exact sizes, all paths vs numpy ==")
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        for kind in ("random", "realrandom"):
            x = signal(n, kind, seed=n)
            ref = np.fft.fft(np.array(x, dtype=complex))
            check("fft          n=%-5d %-10s" % (n, kind), rel_err(F.fft(x), ref), 1e-12)
            check("fft_recursive n=%-4d %-10s" % (n, kind),
                  rel_err(F.fft_recursive(x), ref), 1e-12)

    print("\n== 2. the 16384-point acceptance test ==")
    for kind in ("random", "realrandom", "sine", "impulse", "dc"):
        x = signal(16384, kind, seed=16384)
        ref = np.fft.fft(np.array(x, dtype=complex))

        t0 = time.perf_counter()
        got = F.fft(x)
        t_iter = time.perf_counter() - t0
        err = rel_err(got, ref)
        check("fft n=16384 %-10s" % kind, err, 1e-12)
        print("       |  iterative time %.1f ms" % (t_iter * 1e3))

        got2 = F.fft_radix2_twiddle_table(x)
        check("fft_radix2_twiddle_table n=16384 %-8s" % kind, rel_err(got2, ref), 1e-12)

    x = signal(16384, "random", seed=99)
    ref = np.fft.fft(np.array(x, dtype=complex))
    t0 = time.perf_counter()
    got = F.fft_recursive(x)
    t_rec = time.perf_counter() - t0
    print("       |  recursive time %.1f ms (%.1fx iterative)" % (t_rec * 1e3, t_rec / t_iter))
    check("fft_recursive n=16384", rel_err(got, ref), 1e-12)

    print("\n== 3. ifft round trip ==")
    for n in (8, 64, 1024, 16384):
        x = signal(n, "random", seed=n + 1)
        X = F.fft(x)
        back = F.ifft(X)
        check("ifft(fft(x)) n=%-5d" % n, rel_err(back, x), 1e-12)
    for n in (8, 64, 1024):
        X = signal(n, "random", seed=n + 2)
        back = F.ifft(X)
        ref = np.fft.ifft(np.array(X, dtype=complex))
        check("ifft(X) vs numpy n=%-5d" % n, rel_err(back, ref), 1e-12)

    print("\n== 4. arbitrary length: Bluestein and zero-pad ==")
    for n in (3, 5, 6, 7, 9, 10, 12, 15, 17, 31, 60, 100, 255, 1000, 1023, 4095):
        x = signal(n, "random", seed=n)
        ref = np.fft.fft(np.array(x, dtype=complex))
        check("bluestein    n=%-5d" % n, rel_err(F.bluestein(x), ref), 1e-12)

        # Zero-padding samples the SAME DTFT on a finer grid -- it does not
        # preserve the original bin values.  The only fair comparison is
        # against numpy evaluating the padded sequence.
        m = F.next_pow2(n)
        zp = F.fft_any(x, mode="zero")
        padded = list(x) + [0j] * (m - n)
        ref_pad = np.fft.fft(np.array(padded, dtype=complex))
        check("zero-pad m=%-5d vs padded numpy" % m, rel_err(zp, ref_pad), 1e-12)
        inv = F.ifft(zp)
        check("zero-pad m=%-5d round trip" % m, rel_err(inv, padded), 1e-12)
        # Decimation identity: when n divides m, X_orig[k] == X_pad[k*m/n]
        # exactly (the padded grid contains the original bins as a subset).
        if m % n == 0:
            stride = m // n
            check("zero-pad m=%-5d stride-n bins == orig" % m,
                  rel_err([zp[i * stride] for i in range(n)], ref), 1e-12)

    print("\n== 5. naive DFT reference (O(n^2)) ==")
    for n in (1, 2, 7, 12, 32, 100):
        x = signal(n, "random", seed=n + 3)
        ref = np.fft.fft(np.array(x, dtype=complex))
        check("dft_naive    n=%-5d" % n, rel_err(F.dft_naive(x), ref), 1e-12)
        check("dft_naive if n=%-5d" % n, rel_err(F.dft_naive(x, inverse=True),
                                                np.fft.ifft(np.array(x, dtype=complex))), 1e-12)

    print("\n== 6. auxiliaries ==")
    ok = all(F.next_pow2(n) == int(2 ** np.ceil(np.log2(n))) for n in range(1, 5000))
    print("  next_pow2 matches 2**ceil(log2 n) for n<5000: %s" % ("OK" if ok else "FAIL"))
    if not ok:
        FAILS.append(("next_pow2", 1, 0))

    print("  next_smooth: %s" % [(n, F.next_smooth(n)) for n in (7, 63, 100, 1000)])

    errf = F.rfftfreq(64, 1.0 / 8000.0)
    errn = np.fft.rfftfreq(64, 1.0 / 8000.0)
    check("rfftfreq n=64", rel_err(errf[1:], errn[1:]), 1e-15)

    errf2 = F.fftfreq(16)
    errn2 = np.fft.fftfreq(16)
    check("fftfreq n=16", rel_err(errf2[1:], errn2[1:]), 1e-15)

    mag = F.rfft_magnitude(signal(256, "sine"))
    refmag = np.abs(np.fft.rfft(np.array(signal(256, "sine"))))
    check("rfft_magnitude n=256", rel_err(mag, refmag), 1e-12)

    print("\n== 7. throughput (not a correctness gate) ==")
    for n in (4096, 16384, 65536):
        x = signal(n, "random", seed=n + 4)
        t0 = time.perf_counter()
        for _ in range(3):
            F.fft(x)
        dt = (time.perf_counter() - t0) / 3
        print("  n=%-6d pure-python fft %7.2f ms  (%.2f Msample/s)"
              % (n, dt * 1e3, n / dt / 1e6))

    print("\n== summary ==")
    if FAILS:
        print("  %d/%d checks FAILED" % (len(FAILS), CHECKS))
        for name, err, limit in FAILS:
            print("    - %s  err=%.3e > %.0e" % (name, err, limit))
        return 1
    print("  %d/%d checks passed" % (CHECKS, CHECKS))
    return 0


if __name__ == "__main__":
    sys.exit(main())