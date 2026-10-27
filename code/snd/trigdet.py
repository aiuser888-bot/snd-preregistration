"""Section 7(D): deterministic sin/cos -- the same function on every platform (IEEE-754 binary64 +, -, * and floor only).

Implements: protocol 7(D) (deterministic sin/cos: coefficients, argument reduction, kernels, quadrant rule), 2 (the terms f~ e^{i theta} of U).
Verified by: tests/test_snd.py::test_trigdet_independent_kat_script_matches_module, test_trigdet_error_against_integer_reference, test_trigdet_c_matches_python,
test_trig_kat_file_is_current, test_trigdet_rejects_out_of_domain_and_keeps_shape

The algorithm and its coefficients are those written in scripts/gen_trig_kat.py (a stand-alone scalar version with its own copy of the coefficients) and in
crosscheck/trigdet.c; the three are compared bit for bit by the tests.  Every elementwise numpy operation below is one correctly rounded IEEE-754 operation
(numpy never fuses two ufunc calls into one multiply-add), so the result of `sincos` does not depend on numpy's SIMD kernels, on the library cos/sin of the
platform or on the number of threads.  This replaces the library cos/sin in the float stage of U and U_mon (protocol 7(D)).
"""
import hashlib
import math
import struct

import numpy as np

CONST_BITS = {
    "INVPIO2": "3fe45f306dc9c883", "PIO2_1": "3ff921fb54400000", "PIO2_2": "3dd0b4611a600000", "PIO2_3": "3ba3198a2e000000",
    "S1": "bfc5555555555549", "S2": "3f8111111110f8a6", "S3": "bf2a01a019c161d5", "S4": "3ec71de357b1fe7d", "S5": "be5ae5e68a2b9ceb", "S6": "3de5d93a5acfd57c",
    "C1": "3fa555555555554c", "C2": "bf56c16c16c15177", "C3": "3efa01a019cb1590", "C4": "be927e4f809c52ad", "C5": "3e21ee9ebdb4b1c4", "C6": "bda8fae9be8838d4",
}
_K = {n: np.float64(struct.unpack(">d", bytes.fromhex(b))[0]) for n, b in CONST_BITS.items()}
X_MAX = float(np.float64(4.0) * np.float64(np.pi))          # fl(4 pi) = 12.566370614359172
ABS_TOL = 2.0 ** -50       # 7(D): the bound used for |sin^ - sin| and |cos^ - cos| on 0 <= x <= 4 pi (design analysis: 2^-52; measured on the KAT sample: 2^-53)


def sincos(x):
    """Implements: protocol 7(D).  (sin x, cos x) for float64 x with 0 <= x <= 4 pi, elementwise, shape preserved (a scalar gives 0-d arrays).  Raises ValueError for
    NaN or an argument outside the domain.

      k = floor(fl(fl(x INVPIO2) + 0.5));  t = x - k PIO2_1;  r = (t - k PIO2_2) - k PIO2_3;  z = r r;  v = z r
      S = r + v (S1 + z (S2 + z (S3 + z (S4 + z (S5 + z S6)))))                       [Horner from S6]
      w = z (C1 + z (C2 + z (C3 + z (C4 + z (C5 + z C6)))));  C = 1 - (0.5 z - z w)
      n = k mod 4:  (sin, cos) = (S, C), (C, -S), (-S, -C), (-C, S)."""
    x = np.asarray(x, dtype=np.float64)
    if not bool(np.all((x >= 0.0) & (x <= X_MAX))):
        raise ValueError("trigdet.sincos: argument outside 0 <= x <= 4 pi (or NaN)")
    K = _K
    k = np.floor(x * K["INVPIO2"] + 0.5)
    t = x - k * K["PIO2_1"]
    r = (t - k * K["PIO2_2"]) - k * K["PIO2_3"]
    z = r * r
    v = z * r
    p = K["S2"] + z * (K["S3"] + z * (K["S4"] + z * (K["S5"] + z * K["S6"])))
    s = r + v * (K["S1"] + z * p)
    w = z * (K["C1"] + z * (K["C2"] + z * (K["C3"] + z * (K["C4"] + z * (K["C5"] + z * K["C6"])))))
    c = 1.0 - (0.5 * z - z * w)
    n = k.astype(np.int64) & 3
    sin = np.where(n == 0, s, np.where(n == 1, c, np.where(n == 2, -s, -c)))
    cos = np.where(n == 0, c, np.where(n == 1, -s, np.where(n == 2, -c, s)))
    return sin, cos


def cos_sin(x):
    """Implements: protocol 7(D).  (cos x, sin x) in the order the callers use (the real and imaginary part of e^{ix})."""
    s, c = sincos(x)
    return c, s


KAT_COUNT = 3088
KAT_ROWS_SHA256 = "add3fba4ca32cfe73c22b9e755571153041c9cc218377140979dc60bd92ab986"      # SHA-256 over the 3088 rows [x, sin, cos] (16 hexadecimal digits each, concatenated); also stored in tests/vectors/trig_kat.json


def kat_inputs():
    """Implements: protocol 7(D) (the 3088 qualification angles).  0, tiny values; the neighbourhood of every multiple of pi/2 up to 4 pi; 4 pi - 1e-9 and the binary64 just
    below 4 pi; 3000 angles 4 pi u / 2^64 with u the first 8 bytes (big-endian) of SHA-256(b"trig-kat-%d" % i).  The same list as scripts/gen_trig_kat.py (a test compares them)."""
    pts = [0.0, 5e-324, 1e-300, 1e-8, 1e-3]
    for j in range(0, 9):
        a = j * math.pi / 2
        for _ in range(3):
            pts += [a, math.nextafter(a, 0.0), math.nextafter(a, 100.0)]
            a = math.nextafter(a, 100.0)
    pts += [4 * math.pi - 1e-9, math.nextafter(4 * math.pi, 0.0)]
    for i in range(3000):
        pts.append(4 * math.pi * int.from_bytes(hashlib.sha256(b"trig-kat-%d" % i).digest()[:8], "big") / 2.0 ** 64)
    return np.array([min(p, X_MAX) for p in pts], dtype=np.float64)


def _hex(a):
    return ["%016x" % u for u in np.ascontiguousarray(a, dtype=np.float64).view(np.uint64).tolist()]


def kat_rows(x=None):
    """Implements: protocol 7(D).  The rows [x, sin, cos] (bit patterns) that the algorithm gives for the qualification angles (or for x)."""
    x = kat_inputs() if x is None else x
    s, c = sincos(x)
    return [list(r) for r in zip(_hex(x), _hex(s), _hex(c))]


def kat_digest(rows=None):
    """Implements: protocol 7(D).  SHA-256 hexadecimal digest of the concatenated hexadecimal rows."""
    rows = kat_rows() if rows is None else rows
    return hashlib.sha256("".join("".join(r) for r in rows).encode()).hexdigest()
