"""Known-answer vectors for the deterministic sin/cos of protocol 7(D) -- stand-alone.

This script imports nothing from the `snd` package and no numerics library: it contains only the coefficients (as IEEE-754 binary64 bit patterns), the argument
reduction and the two polynomial kernels of protocol 7(D), written with Python floats (+, -, * and floor only) and the standard modules json, hashlib, struct, math
(math.floor, math.pi, math.nextafter).  Anyone can run it, or port it line by line, and compare the output with `tests/vectors/trig_kat.json` without the
main program.

Implements: protocol 7(D) (deterministic sin/cos: coefficients, argument reduction, kernels, quadrant rule; the KAT inputs), 12.5.1 step 5 (E1: an independent
implementation must reproduce these).
Verified by: tests/test_snd.py::test_trigdet_independent_kat_script_matches_module, test_trigdet_error_against_integer_reference, test_trigdet_c_matches_python,
test_trig_kat_file_is_current

Algorithm (every operation is one IEEE-754 binary64 operation in round-to-nearest-even, performed in the order written, no fused multiply-add, no extended precision):
  domain 0 <= x <= X_MAX = fl(4 pi) = 12.566370614359172; other inputs are rejected.
  k  = floor(fl(fl(x * INVPIO2) + 0.5))                   the nearest integer to x / (pi/2), as a binary64 value 0..8
  t  = x - k * PIO2_1                                     exact (PIO2_1 has 33 significant bits, k <= 8, Sterbenz)
  r  = (t - k * PIO2_2) - k * PIO2_3                      |r| <= pi/4 + 2^-50
  z  = r * r ;  v = z * r
  p  = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)))       Horner, highest coefficient first
  S  = r + v * (S1 + z * p)                               sin kernel on the reduced argument
  w  = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))))
  C  = 1.0 - (0.5 * z - z * w)                            cos kernel on the reduced argument
  quadrant n = k mod 4:   n = 0: (sin, cos) = ( S,  C)    n = 1: ( C, -S)    n = 2: (-S, -C)    n = 3: (-C,  S)
The coefficients are those of the public-domain FreeBSD/Sun fdlibm kernels __kernel_sin, __kernel_cos and of the three-part pi/2 of its medium-size argument reduction.

Usage:  python scripts/gen_trig_kat.py            write tests/vectors/trig_kat.json
        python scripts/gen_trig_kat.py --check    exit 1 if the file differs from what this script generates
"""
import hashlib
import json
import math
import os
import struct
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "vectors", "trig_kat.json")

# Coefficients as binary64 bit patterns (the normative form); the decimal values of fdlibm are in the comments.
CONST_BITS = {
    "INVPIO2": "3fe45f306dc9c883",   # 6.36619772367581382433e-01   2/pi
    "PIO2_1": "3ff921fb54400000",    # 1.57079632673412561417e+00   first 33 bits of pi/2
    "PIO2_2": "3dd0b4611a600000",    # 6.07710050630396597660e-11   second 33 bits of pi/2
    "PIO2_3": "3ba3198a2e000000",    # 2.02226624871116645580e-21   third 33 bits of pi/2
    "S1": "bfc5555555555549",        # -1.66666666666666324348e-01
    "S2": "3f8111111110f8a6",        #  8.33333333332248946124e-03
    "S3": "bf2a01a019c161d5",        # -1.98412698298579493134e-04
    "S4": "3ec71de357b1fe7d",        #  2.75573137070700676789e-06
    "S5": "be5ae5e68a2b9ceb",        # -2.50507602534068634195e-08
    "S6": "3de5d93a5acfd57c",        #  1.58969099521155010221e-10
    "C1": "3fa555555555554c",        #  4.16666666666666019037e-02
    "C2": "bf56c16c16c15177",        # -1.38888888888741095749e-03
    "C3": "3efa01a019cb1590",        #  2.48015872894767294178e-05
    "C4": "be927e4f809c52ad",        # -2.75573143513906633035e-07
    "C5": "3e21ee9ebdb4b1c4",        #  2.08757232129817482790e-09
    "C6": "bda8fae9be8838d4",        # -1.13596475577881948265e-11
}
K = {n: struct.unpack(">d", bytes.fromhex(b))[0] for n, b in CONST_BITS.items()}
X_MAX = 4.0 * math.pi


def bits(x):
    return "%016x" % struct.unpack(">Q", struct.pack(">d", x))[0]


def sincos(x):
    """Return (sin, cos) of x in [0, 4 pi] by the algorithm in the module docstring."""
    if not (0.0 <= x <= X_MAX):
        raise ValueError("argument outside 0 <= x <= 4 pi")
    k = float(math.floor(x * K["INVPIO2"] + 0.5))
    t = x - k * K["PIO2_1"]
    r = (t - k * K["PIO2_2"]) - k * K["PIO2_3"]
    z = r * r
    v = z * r
    p = K["S2"] + z * (K["S3"] + z * (K["S4"] + z * (K["S5"] + z * K["S6"])))
    s = r + v * (K["S1"] + z * p)
    w = z * (K["C1"] + z * (K["C2"] + z * (K["C3"] + z * (K["C4"] + z * (K["C5"] + z * K["C6"])))))
    c = 1.0 - (0.5 * z - z * w)
    n = int(k) & 3
    return ((s, c), (c, -s), (-s, -c), (-c, s))[n]


def inputs():
    """The 3088 KAT angles: 0, tiny values; the neighbourhood of every multiple of pi/2 up to 4 pi (the value and its two upper neighbours, and the neighbour below
    each); 4 pi - 1e-9 and the binary64 just below 4 pi; and 3000 angles 4 pi * u / 2^64 with u the first 8 bytes (big-endian) of SHA-256(b"trig-kat-%d" % i)."""
    pts = [0.0, 5e-324, 1e-300, 1e-8, 1e-3]
    for j in range(0, 9):
        a = j * math.pi / 2
        for _ in range(3):
            pts += [a, math.nextafter(a, 0.0), math.nextafter(a, 100.0)]
            a = math.nextafter(a, 100.0)
    pts += [4 * math.pi - 1e-9, math.nextafter(4 * math.pi, 0.0)]
    for i in range(3000):
        pts.append(4 * math.pi * int.from_bytes(hashlib.sha256(b"trig-kat-%d" % i).digest()[:8], "big") / 2.0 ** 64)
    return [min(p, X_MAX) for p in pts]


def generate():
    xs = inputs()
    rows = []
    for x in xs:
        s, c = sincos(x)
        rows.append([bits(x), bits(s), bits(c)])
    digest = hashlib.sha256("".join("".join(r) for r in rows).encode()).hexdigest()
    return {"description": "Known-answer vectors for the deterministic sin/cos of SND protocol 7(D).  Each row is [x, sin(x), cos(x)] as binary64 bit patterns "
                           "(16 hexadecimal digits, big-endian).  Produced by scripts/gen_trig_kat.py, which uses nothing but the coefficients and the algorithm of 7(D).",
            "constants": CONST_BITS, "domain_max_bits": bits(X_MAX), "count": len(rows), "rows_sha256": digest, "rows": rows}


def dump(doc):
    head = json.dumps({k: v for k, v in doc.items() if k != "rows"}, indent=1, sort_keys=True)[:-2]
    return head + ',\n "rows": [\n' + ",\n".join("  " + json.dumps(r) for r in doc["rows"]) + "\n ]\n}\n"


def main(argv):
    text = dump(generate())
    if "--check" in argv:
        with open(OUT, encoding="utf-8") as f:
            ok = f.read() == text
        print("trig_kat.json: " + ("OK (identical to the output of this script)" if ok else "DIFFERS"))
        return 0 if ok else 1
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote %s (%d rows)" % (os.path.normpath(OUT), len(json.loads(text)["rows"])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
