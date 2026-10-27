"""Section 7(D): the compiled reference engine (crosscheck/ref_engine.c) called from Python.

Implements: protocol 7(D) (compiled implementation of the reference value at P = 128; the caller falls back to highprec.py above 128 bits), 4 (second-tier resolution), 12.2 (U_mon).
Verified by: tests/test_snd.py::test_c_reference_engine_matches_python, test_c_reference_engine_error_analysis, test_c_reference_engine_threads_and_classes

`reference_U_c` returns the same triple (re, im, err) of exact Fractions as highprec.reference_U(w, theta, 128, classes) -- not merely an enclosure that
overlaps it, but (as the tests check) the very same integers, because both round the exact cos/sin to the nearest unit of 2^-128 and the sums are exact.
`engine(exe, threads)` returns a function with the signature of highprec.reference_U that uses the compiled engine for P = 128 and highprec.py for any other
precision; pass it as `engine=` to randtest.randomization_test / highprec.classify.  Nothing here is needed for the registered analysis: it is the independent,
fast implementation that protocol 7(D) allows, and the Python code remains the specification.
"""
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction

import numpy as np

from . import highprec

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crosscheck", "ref_engine.c")
P_ENGINE = 128
FP_FLAGS = ("-ffp-contract=off", "-fno-fast-math")      # the floating-point flags of every C program of the repository (the sources also refuse -ffast-math)


def build_command(gcc, exe, openmp=True, opt="-O3 -funroll-loops"):
    """Implements: protocol 7(D) (build of the compiled engine).  The compiler command line used by `build`."""
    cmd = [gcc] + opt.split() + list(FP_FLAGS) + ["-Wall", "-Wextra", "-Werror", "-o", exe, SOURCE, "-lm"]
    if openmp:
        cmd.insert(1, "-fopenmp")
    return cmd


def build(dest_dir, openmp=True, opt="-O3 -funroll-loops"):
    """Implements: protocol 7(D) (build of the compiled engine).  Compile crosscheck/ref_engine.c into dest_dir and return the executable's path; None if there
    is no C compiler.  With openmp=True the program uses threads when -fopenmp is available (the integer result is the same for any number of threads)."""
    gcc = shutil.which("gcc") or shutil.which("cc")
    if gcc is None:
        return None
    exe = os.path.join(dest_dir, "ref_engine")
    cmd = build_command(gcc, exe, openmp, opt)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode and openmp:                                     # no OpenMP runtime: build the sequential program
        return build(dest_dir, openmp=False, opt=opt)
    if r.returncode:
        raise RuntimeError("cannot build ref_engine: " + r.stderr[-400:])
    return exe


def _s256(h):
    v = int(h, 16)
    return v - (1 << 256) if v >> 255 else v


def _run(exe, args, threads):
    cmd = [exe] + (["-t", str(threads)] if threads else []) + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise ValueError("ref_engine failed (%d): %s" % (r.returncode, r.stderr.strip()))
    sec = [float(l.split()[1]) for l in r.stderr.split("\n") if l.startswith("compute_seconds")]
    return r.stdout.split("\n"), (sec[0] if sec else None)


def reference_U_c(exe, w, theta, classes=None, threads=1, workdir=None, with_seconds=False):
    """Implements: protocol 7(D) (reference value of U at P = 128), 12.2 (U_mon).  Same inputs and the same result as highprec.reference_U(w, theta, 128, classes):
    (re, im, err) exact Fractions with |Re U - re| <= err, |Im U - im| <= err.  With with_seconds=True the pair (result, compute seconds as measured by the program,
    which excludes reading the input files) is returned."""
    w = np.ascontiguousarray(np.asarray(w, dtype="<f8").ravel())
    theta = np.ascontiguousarray(np.asarray(theta, dtype="<f8").ravel())
    if w.shape != theta.shape:
        raise ValueError("w and theta must have the same number of elements")
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        fp, tp = os.path.join(tmp, "f.bin"), os.path.join(tmp, "theta.bin")
        w.tofile(fp)
        theta.tofile(tp)
        if classes is None:
            lines, sec = _run(exe, ["plain", fp, tp], threads)
        else:
            cls, ncls = classes
            cl = np.ascontiguousarray(np.asarray(cls, dtype="<i4").ravel())
            if cl.shape != w.shape:
                raise ValueError("classes must have the same number of elements as theta")
            cp = os.path.join(tmp, "cls.bin")
            cl.tofile(cp)
            lines, sec = _run(exe, ["classes", fp, tp, cp, str(int(ncls))], threads)
    unit = Fraction(1, 1 << P_ENGINE)
    re = im = mass = Fraction(0)
    if lines[0] == "mode plain":
        for l in lines:
            if l.startswith("bucket"):
                _, e, r, i, m = l.split()
                sc = Fraction(2) ** int(e) * unit
                re += _s256(r) * sc
                im += _s256(i) * sc
                mass += int(m, 16) * sc
    else:
        n, R, I, S = {}, {}, {}, {}
        for l in lines:
            p = l.split()
            if p and p[0] == "class":
                c = int(p[1]); n[c] = int(p[2]); R[c] = _s256(p[3]); I[c] = _s256(p[4])
            elif p and p[0] == "mant":
                v = int(p[4], 16) * (1 if p[3] == "+" else -1)
                S[int(p[1])] = S.get(int(p[1]), Fraction(0)) + v * Fraction(2) ** int(p[2])
        for c in n:
            Fc = S.get(c, Fraction(0))
            re += Fc * Fraction(R[c], n[c]) * unit
            im += Fc * Fraction(I[c], n[c]) * unit
            mass += abs(Fc) * unit
    out = (re, im, mass)
    return (out, sec) if with_seconds else out


def engine(exe, threads=1):
    """Implements: protocol 7(D), 4.  A function with the signature of highprec.reference_U(w, theta, P, classes=None) that uses the compiled engine for P = 128
    and highprec.py for every other precision."""
    def ref(w, theta, P, classes=None):
        if P == P_ENGINE:
            return reference_U_c(exe, w, theta, classes, threads)
        return highprec.reference_U(w, theta, P, classes)
    return ref
