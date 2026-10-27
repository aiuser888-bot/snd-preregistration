"""Section 7(D): fixed-order summation and the checks that bound its error.

Implements: protocol 7(D) (numerical correctness of U and V; error bound; qualification of the deterministic sin/cos), 2 (statistic definition: U_b, V_b, U, V), 12.2 (U_mon in a fixed order).
Verified by: tests/test_snd.py::test_numerics_fixed_order_and_sum_checks, test_error_bound_and_trig_qualification, test_near_tie_resolution

What is and is not bit-reproducible
  * theta (protocol 3.1) is: integer arithmetic plus IEEE-754 +, *, / only (philox_ref.py).
  * tree_sum below is: every step is one elementwise IEEE-754 addition in an order fixed by the algorithm, so the sum depends on
    the input values only -- not on numpy's internal blocking, SIMD width, thread count or chunking.
  * cos/sin are the deterministic functions of trigdet.py (protocol 7(D)): IEEE-754 +, -, * and floor in a fixed order, no library call, no fused multiply-add.
    Together with the fixed-order sums, the floating-point U and U_mon are therefore functions of (f~, theta) alone and are reproduced bit for bit by any
    conforming implementation.  Protocol 7(D) still bounds the error of that floating-point value against the real value (u_error_bound), qualifies the
    environment against the known answers (trig_conformance) and protocol 4 resolves re-draws that are closer to the observed value than that bound (highprec.py).
"""
import functools
import hashlib
import math
from fractions import Fraction
import numpy as np

from . import highprec, trigdet

TRIG_ABS_TOL = trigdet.ABS_TOL     # 7(D): |sin^ - sin| and |cos^ - cos| <= 2^-50 for the deterministic sin/cos on 0 <= x <= 4 pi (analysis: 2^-52; measured on the KAT sample: 1.13 * 2^-53)


def tree_sum(x, axis=-1):
    """Implements: protocol 7(D) (fixed reduction order; pairwise algorithm).  Pairwise sum in an explicit order.  Pad with +0.0 at the end to length n = 2^k, then repeat
    x <- x[..., :n/2] + x[..., n/2:] until one element is left.  Works for float64 and complex128 (componentwise)."""
    x = np.moveaxis(np.asarray(x), axis, -1)
    n = x.shape[-1]
    if n == 0:
        return np.zeros(x.shape[:-1], dtype=x.dtype)
    m = 1 << (n - 1).bit_length()
    if m != n:
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (m - n,), dtype=x.dtype)], axis=-1)
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def kahan_sum(a):
    """Implements: protocol 7(D) (Kahan compensated summation).  Sequential in the given order (float sequence)."""
    s = c = 0.0
    for v in a:
        y = v - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def dd_sum(a):
    """Implements: protocol 7(D) (double-double accumulation as the reference).  Knuth two-sum into a hi/lo pair, sequential in the given order."""
    hi = lo = 0.0
    for v in a:
        s = hi + v
        bb = s - hi
        lo += (hi - (s - bb)) + (v - bb)
        hi, lo = s + lo, lo - ((s + lo) - s)          # fast two-sum renormalisation (|s| >= |lo|)
    return hi + lo


def exact_sum(a):
    """Implements: protocol 7(D) (second reference).  Correctly rounded sum of the exact real sum of the inputs (math.fsum)."""
    return math.fsum(a)


def u_terms(ft, theta):
    """Implements: protocol 2 (the terms f~ e^{i theta} of U).  Real and imaginary parts, elementwise (K, L)."""
    cs, sn = trigdet.cos_sin(theta)
    return ft * cs, ft * sn


def u_stat(ft, theta):
    """Implements: protocol 2 (U), 7(D) (fixed order).  U = sum_b sum_i f~_{b,i} e^{i theta_{b,i}}.  Fixed order: tree over positions i within each block, then tree over
    blocks b = 0..K-1 (blocks in ascending index)."""
    re, im = u_terms(ft, theta)
    return complex(tree_sum(tree_sum(re, axis=1)), tree_sum(tree_sum(im, axis=1)))


def v_stat(ft):
    """Implements: protocol 2 (V), 7(D) (fixed order).  V = sum_b L/(2(L-1)) sum_i f~^2.  Same fixed order as u_stat."""
    L = ft.shape[1]
    return float(tree_sum(L / (2.0 * (L - 1)) * tree_sum(ft * ft, axis=1)))


def sum_check(ft, theta):
    """Implements: protocol 7(D).  Compute U and V by two independent algorithms in a fixed order (Kahan; pairwise tree) and compare both with a
    double-double accumulation and with the exactly rounded sum.  Returns the largest |dU|/sqrt(V) and |dV|/V over the pairs
    (tree, Kahan) x (double-double, exact), and V.  Acceptance: dU_rel <= 1e-6 and dV_rel <= 1e-9."""
    re, im = u_terms(ft, theta)
    L = ft.shape[1]
    w = L / (2.0 * (L - 1))
    vb = (w * tree_sum(ft * ft, axis=1))                        # per-block V_b, then summed in four different ways
    flat = lambda a: a.reshape(-1).tolist()
    res = {}
    for name, f in (("tree", None), ("kahan", kahan_sum), ("dd", dd_sum), ("exact", exact_sum)):
        if f is None:
            res[name] = (complex(tree_sum(tree_sum(re, axis=1)), tree_sum(tree_sum(im, axis=1))), float(tree_sum(vb)))
        else:
            res[name] = (complex(f(flat(re)), f(flat(im))), f(vb.tolist()))
    V = res["exact"][1]
    dU = max(abs(res[a][0] - res[b][0]) for a in ("tree", "kahan") for b in ("dd", "exact")) / math.sqrt(V)
    dV = max(abs(res[a][1] - res[b][1]) for a in ("tree", "kahan") for b in ("dd", "exact")) / V
    return dict(dU_rel=dU, dV_rel=dV, V=V, ok=bool(dU <= 1e-6 and dV <= 1e-9))


def class_plan(cls, ncls):
    """Implements: protocol 7(D) (fixed order of U_mon), 12.2 (classes).  For the non-empty classes in ascending class number, the flat indices (C order, i.e.
    ascending (block, position)) of their members.  The order inside a class is the order of summation."""
    c = np.asarray(cls).ravel()
    if c.size and (c.min() < 0 or c.max() >= ncls):
        raise ValueError("class labels must be in 0..ncls-1")
    order = np.argsort(c, kind="stable")
    counts = np.bincount(c, minlength=ncls)
    ends = np.cumsum(counts)
    return [order[e - n:e] for e, n in zip(ends, counts) if n]


def u_mon_stat(ft, theta, plan):
    """Implements: protocol 12.2 (U_mon = sum_c F_c Qbar_c), 7(D) (fixed order).  F_c and Q_c = sum_{i in c} e^{i theta_i} are summed by the pairwise tree over the
    members of the class in plan order; U_mon is the pairwise tree over the classes (ascending) of (F_c / n_c) Q_c, real and imaginary parts separately."""
    cs, sn = trigdet.cos_sin(theta)
    f, cs, sn = ft.ravel(), cs.ravel(), sn.ravel()
    tr, ti = [], []
    for idx in plan:
        w = float(tree_sum(f[idx])) / len(idx)
        tr.append(w * float(tree_sum(cs[idx])))
        ti.append(w * float(tree_sum(sn[idx])))
    return complex(tree_sum(np.array(tr)), tree_sum(np.array(ti)))


def error_bound_formula(K, L, sum_abs, V, plan_dims=None):
    """Implements: protocol 7(D) (worst-case bound on |dU| / sqrt(V) of the floating-point evaluation).  K blocks of L units, sum_abs = sum|f~|, V.
    Uses the absolute cos/sin error TRIG_ABS_TOL of the deterministic sin/cos (checked by trig_conformance) and a binary summation tree of depth d adds at most
    d 2^-53 sum|terms| per component (first order; the higher-order terms are covered by the factor g = 1 / (1 - (d + 4) 2^-53), which is 1 + 4e-15 at d = 35).
    U (plan_dims None): g sqrt(2) (TRIG_ABS_TOL + 2^-53 + d 2^-53) sum|f~| / sqrt(V), d = ceil(log2 L) + ceil(log2 K).
    U_mon (plan_dims = (largest class size, number of classes)): g (sqrt(2) (TRIG_ABS_TOL + d_n 2^-53) + d_n 2^-53 + 2 2^-53 + sqrt(2) d_c 2^-53), times
    sum|f~| / sqrt(V), d_n = ceil(log2 largest class), d_c = ceil(log2 number of classes) (class totals, division and product, and the two trees), d = d_n + d_c in g."""
    u = 2.0 ** -53
    if plan_dims is None:
        d = math.ceil(math.log2(L)) + (math.ceil(math.log2(K)) if K > 1 else 0)
        rel = math.sqrt(2) * (TRIG_ABS_TOL + u + d * u) / (1.0 - (d + 4) * u)
    else:
        nmax, ncl = plan_dims
        dn = math.ceil(math.log2(nmax)) if nmax > 1 else 0
        dc = math.ceil(math.log2(ncl)) if ncl > 1 else 0
        rel = (math.sqrt(2) * (TRIG_ABS_TOL + dn * u) + dn * u + 2 * u + math.sqrt(2) * dc * u) / (1.0 - (dn + dc + 4) * u)
    return float(rel * sum_abs / math.sqrt(V))


def u_error_bound(ft, plan=None):
    """Implements: protocol 7(D) (the bound of error_bound_formula for the data at hand: sum|f~|, V and the class structure taken from ft and `plan`)."""
    K, L = ft.shape
    dims = None if plan is None else (max(len(i) for i in plan), len(plan))
    return error_bound_formula(K, L, float(np.abs(ft).sum()), v_stat(ft), dims)


@functools.lru_cache(maxsize=None)
def trig_conformance():
    """Implements: protocol 7(D) (qualification of the analysis environment for the deterministic sin/cos).  (1) The 3088 qualification angles (trigdet.kat_inputs) must
    give exactly the registered known answers: the SHA-256 digest of the 3088 rows [x, sin, cos] equals trigdet.KAT_ROWS_SHA256 (a different bit anywhere, e.g. from
    flush-to-zero, extended-precision arithmetic or a fused multiply-add, changes it).  (2) The values must be within TRIG_ABS_TOL (2^-50) of the integer
    reference (highprec.sincos_fixed, 80 bits).  Raises RuntimeError otherwise; returns the largest absolute error found in (2).  Cached per process."""
    ang = trigdet.kat_inputs()
    if trigdet.kat_digest() != trigdet.KAT_ROWS_SHA256:
        raise RuntimeError("trigdet.sincos does not reproduce the registered known answers on this platform (numpy %s); protocol 7(D)" % np.__version__)
    s, c = trigdet.sincos(ang)
    worst = 0.0
    for a, si, ci in zip(ang.tolist(), s.tolist(), c.tolist()):
        rc, rs = highprec.sincos_fixed(a, 80)
        worst = max(worst, float(abs(Fraction(ci) - Fraction(rc, 1 << 80))), float(abs(Fraction(si) - Fraction(rs, 1 << 80))))
    if worst > TRIG_ABS_TOL:
        raise RuntimeError("trigdet.sincos differs from the integer reference by %.3g > 2^-50 on the qualification angles (protocol 7(D))" % worst)
    return worst
