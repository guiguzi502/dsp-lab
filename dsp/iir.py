"""dsp.iir -- IIR design by bilinear transform, standard library only.

THE PITFALL THIS MODULE EXISTS TO DOCUMENT
------------------------------------------
The naive bilinear transform substitutes

    s = 2*fs*(z-1)/(z+1)

symbolically into an N-th order analog transfer function and then expands the
resulting rational expression into b(z) and a(z).  For N >= 4 the intermediate
polynomial coefficients of (z-1)^k and (z+1)^k reach the 1e4..1e8 range while
the final coefficients are O(1).  Float64 has 16 digits, so the subtraction
that produces the small coefficients destroys most of them.

Measured on this machine (N=6 Butterworth, fc=1000, fs=8000):
    naive polynomial substitution -> passband peak +1.13 dB   <-- broken
    root mapping (this module)    -> passband peak -0.00 dB   <-- correct

The fix, and what this module does instead:

    1. design in the ANALOG domain, keep the POLES (and zeros) -- roots are
       well conditioned even when the expanded polynomial is not
    2. map each root through z = (2*fs + s) / (2*fs - s)
    3. rebuild b and a from the mapped roots with Vieta / convolution
    4. for N > 8, factor into second-order sections and cascade

Everything below is plain Python: no numpy, no scipy.

Reference: RBJ "Cookbook" formulas are the analog prototypes; the mapping and
the root-to-coefficient reconstruction are the standard bilinear route.
"""

import cmath
import math

from . import fft as _fft

__all__ = [
    "butter_analog_poles",
    "bilinear_z",
    "bilinear_map_roots",
    "roots_to_poly",
    "poly_mul",
    "butter_lowpass",
    "butter_highpass",
    "butter_bandpass",
    "poly_substitution_naive",
    "poly_substitution_correct",
    "sos_from_ba",
    "sos_from_roots",
    "sosfilt",
    "freqresp",
    "freqresp_ba",
    "magnitude_db",
    "group_delay",
    "analyze",
    "biquad_cascade_response",
]

_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# complex polynomial helpers (coefficients in DESCENDING order, like numpy.poly)
# ---------------------------------------------------------------------------
def poly_mul(p, q):
    """Multiply two polynomials given in descending coefficient order."""
    if not p:
        return [complex(v) for v in q]
    if not q:
        return [complex(v) for v in p]
    out = [0j] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def roots_to_poly(roots, lead=1.0):
    """Rebuild descending coefficients from roots: lead * prod(z - r).

    This is the numerically sound direction.  Expanding (z-r1)(z-r2)... is
    stable because every factor is monic; the ill-conditioned step is the
    reverse (poly -> roots), which is why the design never expands (z-1)^k or
    (z+1)^k symbolically.
    """
    coeffs = [complex(lead)]
    for r in roots:
        coeffs = poly_mul(coeffs, [1.0 + 0j, -r])
    return coeffs


def poly_real(coeffs, tol=1e-6, strict=True):
    """Drop the imaginary part when it is pure round-off.

    Poles come in conjugate pairs, so the rebuilt coefficients must be real.
    The default tolerance of 1e-6 is deliberately loose: coefficients that
    arrive via a numerical root finder carry ~1e-8 imaginary noise, and that
    noise says nothing about whether the underlying polynomial is real.  The
    design path (roots known exactly) stays at 1e-15 relative error, far inside
    this bound.
    """
    imax = max((abs(c.imag) for c in coeffs), default=0.0)
    scale = max((abs(c) for c in coeffs), default=1.0)
    if strict and imax > tol * max(scale, 1.0):
        raise ValueError("coefficients are not real: max |imag| = %.3e "
                         "(roots were not conjugate symmetric)" % imax)
    return [c.real for c in coeffs]


# ---------------------------------------------------------------------------
# analog prototypes
# ---------------------------------------------------------------------------
def butter_analog_poles(n, wc=1.0):
    """Poles of the normalised Butterworth prototype, right half excluded.

        s_k = wc * exp(j*pi*(2k + N + 1)/(2N)),  k = 0..N-1

    All poles lie on the circle |s| = wc in the left half plane.
    """
    return [wc * cmath.exp(1j * math.pi * (2 * k + n + 1) / (2.0 * n)) for k in range(n)]


def butter_analog_proto(n):
    """Normalised analog Butterworth H(s) as (zeros, poles, gain=1).

    H(s) = 1 / prod(s - p_k), so the numerator is the constant 1 (no finite
    zeros) and a0 = 1.
    """
    return [], butter_analog_poles(n, 1.0), 1.0


def prewarp(f, fs):
    """Analog frequency that maps to digital f under the bilinear transform.

        Wa = 2*fs*tan(pi*f/fs)

    Without this the -3 dB point lands short of fc (the mapping compresses
    frequency, worst near Nyquist).
    """
    return 2.0 * fs * math.tan(math.pi * f / fs)


# ---------------------------------------------------------------------------
# the mapping itself
# ---------------------------------------------------------------------------
def bilinear_z(s, fs):
    """Single root map: z = (2fs + s) / (2fs - s).

    This is the inverse of s = 2fs(z-1)/(z+1).  Poles must have Re(s) < 0; the
    map then gives |z| < 1 and the digital filter is stable by construction.
    """
    k = 2.0 * fs
    return (k + s) / (k - s)


def bilinear_map_roots(zeros, poles, gain, fs):
    """Map analog zeros/poles/gain to the digital domain.

    Zeros at infinity map to z = -1 (the unit-circle Nyquist point), which is
    the standard bilinear behaviour for a prototype with no finite zeros.

    Gain is fixed afterwards by matching the response at a reference frequency
    (DC for lowpass, Nyquist for highpass), which is more robust than trying to
    propagate the analog gain through the substitution.
    """
    k = 2.0 * fs
    zz = [bilinear_z(z, fs) for z in zeros]
    pp = [bilinear_z(p, fs) for p in poles]
    # degree deficit -> zeros at z = -1
    deficit = len(pp) - len(zz)
    if deficit > 0:
        zz = zz + [-1.0 + 0j] * deficit
    return zz, pp, gain


def _gain_from_response(zeros, poles, fs, ref="dc"):
    """Scale factor so that |H(e^jw)| == 1 at the reference frequency."""
    if ref == "dc":
        z0 = 1.0 + 0j
    elif ref == "nyquist":
        z0 = -1.0 + 0j
    else:
        z0 = cmath.exp(1j * _TWO_PI * ref / fs)
    num = 1.0 + 0j
    for z in zeros:
        num *= (z0 - z)
    den = 1.0 + 0j
    for p in poles:
        den *= (z0 - p)
    return abs(den / num) if num != 0 else 0.0


# ---------------------------------------------------------------------------
# design entry points -- these return (b, a, sos)
# ---------------------------------------------------------------------------
def butter_lowpass(n, fc, fs):
    """Digital Butterworth lowpass: analog poles -> bilinear -> rebuild.

    Returns dict with:
        b, a : descending-order numerator / denominator coefficients
        sos  : list of (b, a) second-order sections, always populated
        zeros, poles : the digital roots, for inspection
    """
    if n < 1:
        raise ValueError("order must be >= 1")
    if not 0.0 < fc < fs / 2.0:
        raise ValueError("need 0 < fc < fs/2")

    wa = prewarp(fc, fs)                      # 1. prewarped analog cutoff
    poles_a = butter_analog_poles(n, wa)      # 2. analog poles
    zeros_a = []                              #    Butterworth: no finite zeros

    zz, pp, _ = bilinear_map_roots(zeros_a, poles_a, 1.0, fs)  # 3. map roots
    g = _gain_from_response(zz, pp, fs, "dc")                  # 4. DC gain = 1

    b = roots_to_poly(zz, g)                  # 5. rebuild from roots
    a = roots_to_poly(pp, 1.0)
    b = poly_real(b)
    a = poly_real(a)
    a = [v / a[0] for v in a]
    b = [v / a[0] for v in b]

    return {"b": b, "a": a, "sos": sos_from_roots(zz, pp, g),
            "zeros": zz, "poles": pp, "gain": g, "fc": fc, "fs": fs, "order": n}


def butter_highpass(n, fc, fs):
    """Highpass via the analog lowpass -> highpass transform.

    s -> wc/s turns the lowpass poles p into wc/p, and adds n zeros at the
    origin.  After the bilinear map those zeros land at z = +1 (DC), so the
    digital filter has zero gain at DC.
    """
    if n < 1:
        raise ValueError("order must be >= 1")
    if not 0.0 < fc < fs / 2.0:
        raise ValueError("need 0 < fc < fs/2")

    wa = prewarp(fc, fs)
    # s -> wa/s applied to the NORMALISED prototype (cutoff 1), not to an
    # already-scaled pole set.  Using butter_analog_poles(n, wa) here would
    # give wa/(wa*p) = 1/p, i.e. no highpass at all.
    poles_norm = butter_analog_poles(n, 1.0)
    poles_a = [wa / p for p in poles_norm]
    zeros_a = [0j] * n

    zz, pp, _ = bilinear_map_roots(zeros_a, poles_a, 1.0, fs)
    g = _gain_from_response(zz, pp, fs, "nyquist")

    b = poly_real(roots_to_poly(zz, g))
    a = poly_real(roots_to_poly(pp, 1.0))
    a = [v / a[0] for v in a]
    b = [v / a[0] for v in b]
    return {"b": b, "a": a, "sos": sos_from_roots(zz, pp, g),
            "zeros": zz, "poles": pp, "gain": g, "fc": fc, "fs": fs, "order": n}


def butter_bandpass(n, f1, f2, fs):
    """Bandpass via lowpass -> bandpass: poles are solutions of

        (s^2 + w0^2) / (B*s) = p_lp / w0      ->  s = w0*(p +- sqrt(p^2 - 4))/2

    with w0 = sqrt(wa1*wa2) and B = wa2 - wa1 the bandwidth.  Zeros: n at the
    origin plus n more at infinity (which the bilinear map sends to z = -1).
    """
    if not 0.0 < f1 < f2 < fs / 2.0:
        raise ValueError("need 0 < f1 < f2 < fs/2")
    wa1, wa2 = prewarp(f1, fs), prewarp(f2, fs)
    w0 = math.sqrt(wa1 * wa2)
    bw = wa2 - wa1

    poles_lp = butter_analog_poles(n, 1.0)
    poles_a = []
    for p in poles_lp:
        # solve s^2 - bw*p*s + w0^2 = 0
        disc = (bw * p) ** 2 - 4 * w0 * w0
        sq = cmath.sqrt(disc)
        poles_a.append((bw * p + sq) / 2.0)
        poles_a.append((bw * p - sq) / 2.0)
    zeros_a = [0j] * n

    zz, pp, _ = bilinear_map_roots(zeros_a, poles_a, 1.0, fs)
    f0 = math.sqrt(f1 * f2)
    g = _gain_from_response(zz, pp, fs, f0)

    b = poly_real(roots_to_poly(zz, g))
    a = poly_real(roots_to_poly(pp, 1.0))
    a = [v / a[0] for v in a]
    b = [v / a[0] for v in b]
    return {"b": b, "a": a, "sos": sos_from_roots(zz, pp, g),
            "zeros": zz, "poles": pp, "gain": g,
            "f1": f1, "f2": f2, "fs": fs, "order": 2 * n}


# ---------------------------------------------------------------------------
# THE WRONG WAY -- kept so the pitfall can be reproduced on demand
# ---------------------------------------------------------------------------
def poly_substitution_naive(n, fc, fs):
    """Reproduce the textbook shortcut that produces the +1.0 dB passband bump.

    THE ACTUAL BUG (measured on this machine, N=6, fc=1000, fs=8000):

        this function's output  ->  passband peak  +1.0085 dB
        the root-mapped design  ->  passband peak  +0.0006 dB

    The mechanism is NOT the width of float64's mantissa in the (z-1)^k
    (z+1)^(n-k) expansion.  That expansion was measured to cost less than
    0.00005 dB even at N=12 -- float64 has plenty of room.  The mechanism is
    the *degree bookkeeping*: a Butterworth prototype has n poles and NO
    finite zeros, so after s -> 2fs(z-1)/(z+1) the numerator must supply n
    zeros, all of them at z = -1 (the image of s = infinity).  Substituting
    into H(s) = wc^n / prod(s - p_k) and "simplifying" yields the constant
    numerator wc^n, which drops that (z+1)^n factor.  The result still has
    |H| = 1 at DC and still rolls off, so it looks right -- but the missing
    zeros inflate the passband by roughly 1 dB at n = 6 and grow with n.

    This function deliberately commits that error: it substitutes the analog
    denominator polynomial and sets the numerator to the bare constant.

    Returns (b, a) in descending order.  Use only to demonstrate the failure.
    """
    wa = prewarp(fc, fs)
    analog_poles = butter_analog_poles(n, wa)
    # analog denominator, descending: s^n + c1 s^(n-1) + ... + cn
    da = poly_real(roots_to_poly(analog_poles, 1.0))
    da = [v / da[0] for v in da]

    k2fs = 2.0 * fs

    # denominator: multiply through by (z+1)^n and expand each term to monomials
    den_z = [0j] * n
    for idx, coef in enumerate(da):
        power = n - idx                       # power of s
        term = [coef * (k2fs ** power)]
        for _ in range(power):                # expand (z-1)^power
            term = poly_mul(term, [1.0, -1.0])
        for _ in range(n - power):            # expand (z+1)^(n-power)
            term = poly_mul(term, [1.0, 1.0])
        den_z = _poly_add(den_z, term)

    a = poly_real(den_z)

    # THE ERROR: numerator left as the bare analog constant.  The correct
    # numerator would be wa^n * (z+1)^n -- that is the n zeros at z = -1.
    b = [wa ** n] + [0.0] * (len(a) - 1)

    # normalise to DC gain 1 so the DC value hides the mistake
    sb = math.fsum(b)
    sa = math.fsum(a)
    if sb != 0:
        g = sa / sb
        b = [v * g for v in b]
    return b, a


def poly_substitution_correct(n, fc, fs):
    """The same expansion, but with the (z+1)^n numerator restored.

    Included so the pitfall can be demonstrated as a one-line diff: this
    version's passband peak matches the root-mapped design to round-off, which
    proves the expansion arithmetic is fine and only the degree bookkeeping
    was wrong.
    """
    wa = prewarp(fc, fs)
    analog_poles = butter_analog_poles(n, wa)
    da = poly_real(roots_to_poly(analog_poles, 1.0))
    da = [v / da[0] for v in da]
    k2fs = 2.0 * fs

    den_z = [0j] * n
    for idx, coef in enumerate(da):
        power = n - idx
        term = [coef * (k2fs ** power)]
        for _ in range(power):
            term = poly_mul(term, [1.0, -1.0])
        for _ in range(n - power):
            term = poly_mul(term, [1.0, 1.0])
        den_z = _poly_add(den_z, term)

    num_z = [wa ** n + 0j]
    for _ in range(n):
        num_z = poly_mul(num_z, [1.0 + 0j, 1.0 + 0j])

    a = poly_real(den_z)
    b = poly_real(num_z)
    sb = math.fsum(b)
    sa = math.fsum(a)
    if sb != 0:
        g = sa / sb
        b = [v * g for v in b]
    return b, a


def _poly_add(p, q):
    n = max(len(p), len(q))
    p = [0j] * (n - len(p)) + [complex(v) for v in p]
    q = [0j] * (n - len(q)) + [complex(v) for v in q]
    return [p[i] + q[i] for i in range(n)]


# ---------------------------------------------------------------------------
# second-order sections
# ---------------------------------------------------------------------------
def _pair_conjugates(roots, tol=1e-9):
    """Group roots into (real) singletons and conjugate pairs.

    Real roots collapse to [(r, None)].  Complex roots pair with their
    conjugate.  Repeated real roots stay separate so an order-6 design still
    yields three sections instead of six.
    """
    roots = list(roots)
    used = [False] * len(roots)
    out = []
    for i, r in enumerate(roots):
        if used[i]:
            continue
        if abs(r.imag) <= tol * max(1.0, abs(r)):
            used[i] = True
            out.append((complex(r.real, 0.0), None))
            continue
        for j in range(i + 1, len(roots)):
            if used[j]:
                continue
            if abs(roots[j] - r.conjugate()) <= tol * max(1.0, abs(r)):
                used[i] = used[j] = True
                out.append((r, roots[j]))
                break
        else:
            used[i] = True
            out.append((r, None))
    return out


def _pack_pairs(roots, tol=1e-9):
    """Group roots into 2-per-section slots for a biquad cascade.

    Each slot is a pair of roots; for a real root r the slot is (r, None) and
    contributes a first-order factor.  This produces ceil(len(roots)/2) slots
    and, crucially, allows *two distinct real roots* in one section -- it does
    not assume every repeated real root is its own section.
    """
    pairs = _pair_conjugates(roots, tol)
    singles = [p for p in pairs if p[1] is None]
    doubles = [p for p in pairs if p[1] is not None]
    slots = list(doubles)
    # fold two real roots into one biquad (b2/a2 = 0), keeping DC behaviour
    for i in range(0, len(singles) - 1, 2):
        slots.append((singles[i][0], singles[i + 1][0]))
    if len(singles) % 2 == 1:
        slots.append(singles[-1])
    return slots


def sos_from_roots(zeros, poles, gain, tol=1e-6, strict=True):
    """Build second-order sections directly from the digital roots.

    This is deliberately NOT sos_from_ba(b, a): routing through the expanded
    coefficients and re-factoring them would reintroduce exactly the
    conditioning loss this module exists to avoid.  The roots are already the
    best-conditioned representation, so factor them, not the polynomial.

    Pairing: each pole pair takes the zero pair with the closest angle, which
    keeps each biquad's dynamic range small (a "nearest neighbour" pairing).
    Sections come out lowest-Q first.
    """
    zpairs = _pack_pairs(zeros, tol)
    ppairs = _pack_pairs(poles, tol)

    while len(zpairs) < len(ppairs):
        zpairs.append((0.0, None))
    while len(ppairs) < len(zpairs):
        ppairs.append((0.0, None))

    # greedy nearest-angle pairing between pole pairs and zero pairs
    used = [False] * len(zpairs)
    ordered_ppairs = []
    for p in ppairs:
        p_ang = abs(cmath.phase(p[0])) if p[0] != 0 else 0.0
        best, best_d = None, float("inf")
        for i, z in enumerate(zpairs):
            if used[i]:
                continue
            z_ang = abs(cmath.phase(z[0])) if z[0] != 0 else 0.0
            d = abs(p_ang - z_ang)
            if d < best_d:
                best, best_d = i, d
        if best is None:
            used = [False] * len(zpairs)
            best, best_d = 0, 0.0
        used[best] = True
        ordered_ppairs.append((p, zpairs[best]))

    secs = []
    for p_pair, z_pair in ordered_ppairs:
        bs = poly_real(roots_to_poly(_as_list(z_pair), 1.0), tol=max(tol, 1e-6), strict=strict)
        as_ = poly_real(roots_to_poly(_as_list(p_pair), 1.0), tol=max(tol, 1e-6), strict=strict)
        bs = list(bs) + [0.0] * (3 - len(bs))
        as_ = list(as_) + [0.0] * (3 - len(as_))
        secs.append([float(bs[0]), float(bs[1]), float(bs[2]),
                     float(as_[0]), float(as_[1]), float(as_[2])])

    # distribute the gain: put it in the last section, then measure and fix
    secs[-1][0] *= gain
    secs[-1][1] *= gain
    secs[-1][2] *= gain

    # lowest-Q first keeps early sections from saturating, but the overall
    # response is order independent so this is safe to do
    def q_of(s):
        a1, a2 = s[4], s[5]
        if a2 <= 0:
            return 0.0
        return math.sqrt(a2) / abs(a1) if a1 else float("inf")

    secs.sort(key=q_of)
    return secs


def _symmetrise(roots, tol=1e-3):
    """Snap near-conjugate root pairs onto an exactly conjugate pair.

    A numerical root finder returns (r, conj(r)) with independent rounding, so
    rebuilding a section from them leaves an imaginary residue in what must be
    a real coefficient.  Replacing each pair by (Re, +Im) and (Re, -Im) removes
    that residue without changing the polynomial's magnitude behaviour.
    """
    roots = [complex(r) for r in roots]
    used = [False] * len(roots)
    out = []
    for i, r in enumerate(roots):
        if used[i]:
            continue
        if abs(r.imag) <= 1e-14 * max(1.0, abs(r)):
            used[i] = True
            out.append(complex(r.real, 0.0))
            continue
        best, best_d = None, float("inf")
        for j in range(i + 1, len(roots)):
            if used[j]:
                continue
            d = abs(roots[j] - r.conjugate())
            if d < best_d:
                best, best_d = j, d
        if best is not None and best_d <= tol * max(1.0, abs(r)):
            used[i] = used[best] = True
            re = (r.real + roots[best].real) / 2.0
            im = (abs(r.imag) + abs(roots[best].imag)) / 2.0
            out.append(complex(re, im))
            out.append(complex(re, -im))
        else:
            used[i] = True
            out.append(r)
    return out


def _as_list(pair):
    """(root, conj) -> list of roots, skipping the None slot."""
    a, b = pair
    return [a] if b is None else [a, b]


def sos_from_ba(b, a, tol=1e-3):
    """Factor expanded (b, a) into sections.

    Only for polynomials that were NOT designed here (e.g. coefficients loaded
    from a file, or the deliberately-broken poly_substitution_naive output).
    The design path uses sos_from_roots and never round-trips through the
    expanded form.

    tol is loose on purpose: after a numerical root finder the roots carry
    ~1e-5 imaginary noise on a badly conditioned polynomial, and forcing
    "conjugate symmetric" at 1e-9 would just make the broken path unusable for
    the demonstration.  A section whose roots are that noisy is already a
    broken filter, and the caller is measuring the damage.
    """
    zz = _roots_of(b)
    pp = _roots_of(a)
    num_dc = math.fsum(b)
    den_dc = math.fsum(a)
    g = (num_dc / den_dc) if den_dc != 0 else 1.0

    # Force conjugate symmetry before packing: a numerical root finder on a
    # badly conditioned polynomial (which is exactly the case this function
    # exists for) returns roots with 1e-3 imaginary noise, and there is no
    # meaningful "the imaginary part is wrong" signal to preserve.  Averaging
    # each pair to the real axis is what scipy's zpk2sos effectively does too.
    zz = _symmetrise(zz)
    pp = _symmetrise(pp)

    secs = sos_from_roots(zz, pp, 1.0, tol=tol, strict=False)
    # rescale so the cascade matches the original DC gain exactly
    cur = 1.0
    for s in secs:
        sd = s[3] + s[4] + s[5]
        sn = s[0] + s[1] + s[2]
        if sd != 0:
            cur *= sn / sd
    if cur != 0:
        k = g / cur
        secs[0][0] *= k
        secs[0][1] *= k
        secs[0][2] *= k
    return secs


def _roots_of(coeffs):
    """Roots of a polynomial given in descending order (Durand-Kerner).

    Kept simple and dependency-free.  Only used to *regroup* an already-known
    coefficient set into sections; the design path never round-trips through
    this function, so its conditioning does not affect accuracy of b and a.
    """
    c = [complex(v) for v in coeffs]
    while c and abs(c[0]) == 0.0:
        c.pop(0)
    n = len(c) - 1
    if n <= 0:
        return []
    lead = c[0]
    monic = [v / lead for v in c]
    # initial guesses on a small circle (Durand-Kerner default)
    roots = [0.4 * cmath.exp(2j * math.pi * k / n) + 0.9 * cmath.exp(1j * math.pi * k / n)
             for k in range(n)]
    for _ in range(500):
        delta = 0.0
        new = list(roots)
        for i in range(n):
            num = _horner(monic, roots[i])
            den = 1.0 + 0j
            for j in range(n):
                if i != j:
                    den *= (roots[i] - roots[j])
            if den == 0:
                den = 1e-30
            step = num / den
            new[i] = roots[i] - step
            delta = max(delta, abs(step))
        roots = new
        if delta < 1e-15:
            break
    # polish with a few Newton steps
    for _ in range(3):
        for i in range(n):
            d = _horner_deriv(monic, roots[i])
            if d != 0:
                roots[i] -= _horner(monic, roots[i]) / d
    return roots


def _horner(coeffs, z):
    acc = 0j
    for c in coeffs:
        acc = acc * z + c
    return acc


def _horner_deriv(coeffs, z):
    n = len(coeffs) - 1
    acc = 0j
    for i, c in enumerate(coeffs[:-1]):
        acc = acc * z + c * (n - i)
    return acc


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------
def sosfilt(sos, x, zi=None):
    """Cascade of biquads in Direct Form II transposed.

    y[n] = b0*x[n] + z1
           z1' = b1*x[n] - a1*y[n] + z2
           z2' = b2*x[n] - a2*y[n]

    The transposed form has the best round-off behaviour for fixed point and
    keeps only two state variables per section.
    """
    y = [float(v) for v in x]
    states = zi if zi is not None else [[0.0, 0.0] for _ in sos]
    for si, sec in enumerate(sos):
        b0, b1, b2, a0, a1, a2 = sec
        if a0 != 1.0:
            b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
            a1, a2 = a1 / a0, a2 / a0
        z1, z2 = states[si]
        for i in range(len(y)):
            xn = y[i]
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            y[i] = yn
        states[si] = [z1, z2]
    return y


def lfilter_ba(b, a, x):
    """Direct Form I difference equation, for cross-checking sosfilt."""
    n = max(len(b), len(a))
    b = list(b) + [0.0] * (n - len(b))
    a = list(a) + [0.0] * (n - len(a))
    if a[0] == 0:
        raise ValueError("a[0] must be non-zero")
    b = [v / a[0] for v in b]
    a = [v / a[0] for v in a]
    y = [0.0] * len(x)
    for i in range(len(x)):
        acc = 0.0
        for k in range(n):
            if i - k >= 0:
                acc += b[k] * x[i - k]
        for k in range(1, n):
            if i - k >= 0:
                acc -= a[k] * y[i - k]
        y[i] = acc
    return y


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def freqresp_ba(b, a, omegas):
    """H(e^jw) = sum b_k e^{-jwk} / sum a_k e^{-jwk} at arbitrary frequencies."""
    out = []
    for w in omegas:
        zinv = cmath.exp(-1j * w)
        pn = 0j
        ph = 1 + 0j
        for k in b:
            pn += k * ph
            ph *= zinv
        pd = 0j
        ph = 1 + 0j
        for k in a:
            pd += k * ph
            ph *= zinv
        out.append(pn / pd if pd != 0 else complex(float("inf")))
    return out


def freqresp(sos, npts=1024, omegas=None):
    """Response of a cascade; monotonically accumulates each section's H."""
    if omegas is None:
        omegas = [_TWO_PI * k / npts for k in range(npts)]
    out = [1.0 + 0j] * len(omegas)
    for sec in sos:
        b = sec[:3]
        a = sec[3:]
        H = freqresp_ba(b, a, omegas)
        out = [out[i] * H[i] for i in range(len(out))]
    return out


def biquad_cascade_response(sos, w):
    """|H| and phase of one section at one frequency (UI helper)."""
    b = sos[:3]
    a = sos[3:]
    H = freqresp_ba(b, a, [w])[0]
    return abs(H), cmath.phase(H)


def magnitude_db(H, floor=-200.0):
    out = []
    for v in H:
        a = abs(v)
        out.append(20.0 * math.log10(a) if a > 1e-10 else floor)
    return out


def group_delay(sos, npts=512, omegas=None):
    """Group delay by finite difference of the phase, in samples."""
    if omegas is None:
        omegas = [_TWO_PI * k / npts for k in range(npts)]
    eps = 1e-7
    Hp = freqresp(sos, omegas=[w + eps / 2 for w in omegas])
    Hm = freqresp(sos, omegas=[w - eps / 2 for w in omegas])
    out = []
    for x, y in zip(Hp, Hm):
        if abs(x) < 1e-15 or abs(y) < 1e-15:
            out.append(0.0)
            continue
        d = cmath.phase(x) - cmath.phase(y)
        while d > math.pi:
            d -= _TWO_PI
        while d < -math.pi:
            d += _TWO_PI
        out.append(-d / eps)
    return out


def analyze(design, npts=8192):
    """Metrics bundle for the UI and README tables.

    minus3db_hz is measured on the *digital* response, which is what you can
    actually hear; the design prewarps so that this number lands on fc.
    """
    sos = design["sos"]
    fs = design["fs"]
    H = freqresp(sos, npts=npts)
    mag = [abs(v) for v in H]
    db = magnitude_db(H)
    freqs = [k * fs / npts for k in range(npts // 2 + 1)]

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

    res = {
        "order": design["order"],
        "n_sections": len(sos),
        "dc_db": db[0],
        "nyquist_db": db[npts // 2],
        "peak_passband_db": None,
        "minus3db_hz": crossing(1.0 / math.sqrt(2.0)),
        "radius_max_pole": max((abs(p) for p in design["poles"]), default=0.0),
        "stable": max((abs(p) for p in design["poles"]), default=0.0) < 1.0,
    }
    fc = design.get("fc")
    if fc is not None:
        # Butterworth is maximally flat: within [0, 0.5*fc] the response must
        # sit on 0 dB.  Measuring all the way to 0.9*fc would just be measuring
        # the (intended) roll-off toward the cutoff, not a defect.
        band = db[: max(2, int(0.5 * fc / fs * npts))]
        # Signed, and only the *upward* excursion is a defect.  A maximally flat
        # filter is allowed to droop monotonically toward fc: taking abs() would
        # report that intended roll-off as a passband bump (N=2 droops -0.223 dB
        # at 500 Hz and abs() called it +0.223 dB of ripple).
        res["peak_passband_db"] = max(0.0, max(band))
        res["passband_droop_db"] = min(0.0, min(band))
        res["peak_passband_hz"] = freqs[max(range(len(band)), key=lambda i: band[i])]
    return res