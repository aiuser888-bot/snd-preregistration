"""Protocol 7(D): measured cost of the reference value of U at 128 bits -- pure Python (highprec.py) against the compiled engine (crosscheck/ref_engine.c) -- and the
figure docs/audits/engine_timing.svg drawn from the measurement.  Writes results/engine_timing.json.

Implements: protocol 7(D) (cost of the reference value; the numbers the protocol quotes for the compiled engine), 4 (second tier).
Verified by: tests/test_snd.py::test_engine_timing_file_and_figure_are_consistent, test_c_reference_engine_matches_python

What is measured, and what is not.
  * Pure Python: highprec.reference_U at 128 bits on 20 000 terms, the fastest of 5 runs (the same measurement as scripts/check_numerics.py).
  * Compiled engine: N = 10^5, 10^6, 10^7 terms (f~ centred Bernoulli(0.2) samples, angles of the protocol 3.1 generator, m = 0), the fastest of several runs (3-5), one
    thread and all available cores; the time is the one the program reports for its compute loop (reading the input files is excluded; it is a few percent).
  * At N = 10^5 the engine's result (U and U_mon) is compared with the pure-Python reference: the exact same Fractions are required.
  * The registered scale N = 1.2e10 is NOT measured.  The extrapolation multiplies the measured time per term, which the three sizes show to be constant
    (the largest deviation from the mean is reported), by 1.2e10 (the engine's value is the one at the largest N).  Cache and memory effects at 10^10 terms are not covered.

Usage:  python scripts/measure_engine.py             measure and write results/engine_timing.json and docs/audits/engine_timing.svg
        python scripts/measure_engine.py --plot      redraw docs/audits/engine_timing.svg from the stored measurement (no timing)
        python scripts/measure_engine.py --check     exit 1 if the stored figure is not the drawing of the stored measurement
"""
import json, math, os, platform, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
JSON_PATH = os.path.join(ROOT, "results", "engine_timing.json")
SVG_PATH = os.path.join(ROOT, "docs", "audits", "engine_timing.svg")
N_FULL = 1.2e10


def machine():
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gcc = shutil.which("gcc")
    ver = subprocess.run([gcc, "--version"], capture_output=True, text=True).stdout.split("\n")[0] if gcc else None
    return dict(cpu=cpu or platform.processor() or platform.machine(), cores=os.cpu_count(), python=platform.python_version(), numpy=np.__version__, compiler=ver,
                build="gcc -O3 -funroll-loops -fopenmp (crosscheck/ref_engine.c)")


def measure():
    from snd import highprec, refengine
    from snd.design import seed_to_key, seed_material
    from snd.randtest import draw_theta
    from snd.stats import center_two_way
    tmp = tempfile.mkdtemp(prefix="engine_timing_")
    try:
        exe = refengine.build(tmp)
        if exe is None:
            raise SystemExit("no C compiler: nothing to measure")
        key = seed_to_key(seed_material(bytes(range(64)), 1))
        rng = np.random.default_rng(20261401)
        cores = os.cpu_count() or 1
        out = dict(machine=machine(), engine=[], python={}, N_full=N_FULL)
        # pure Python
        ang = np.random.default_rng(1).uniform(0, 4 * math.pi, 20000)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            highprec.reference_U(np.ones(20000), ang, 128)
            times.append(time.perf_counter() - t0)
        out["python"] = dict(terms=20000, repeats=5, us_per_term=min(times) / 20000 * 1e6, all_us_per_term=[t / 20000 * 1e6 for t in times])
        # equality at N = 1e5
        K, L = 100, 1000
        ft = center_two_way(1.25 * (rng.random((K, L)) < 0.2) - 0.25)
        th = draw_theta(key, K, L, 0)
        cls = (rng.integers(0, 50, (K, L)), 50)
        eq = []
        for classes in (None, cls):
            t0 = time.perf_counter()
            ref = highprec.reference_U(ft, th, 128, classes)
            tp = time.perf_counter() - t0
            got = refengine.reference_U_c(exe, ft, th, classes, threads=1)
            eq.append(dict(classes=classes is not None, terms=K * L, identical=bool(got == ref), python_seconds=tp))
        out["equality_at_1e5"] = eq
        # compiled engine at three sizes
        for K, L, reps in ((100, 1000, 5), (100, 10000, 3), (1000, 10000, 3)):
            ft = center_two_way(1.25 * (rng.random((K, L)) < 0.2) - 0.25)
            th = draw_theta(key, K, L, 0)
            n = K * L
            row = dict(terms=n)
            for threads in sorted({1, cores}):
                secs = []
                for _ in range(reps):
                    _, sec = refengine.reference_U_c(exe, ft, th, None, threads=threads, with_seconds=True)
                    secs.append(sec)
                row["threads_%d" % threads] = dict(repeats=reps, seconds=min(secs), us_per_term=min(secs) / n * 1e6, all_seconds=secs)
            out["engine"].append(row)
        one = [r["threads_1"]["us_per_term"] for r in out["engine"]]
        mean = sum(one) / len(one)
        out["linearity_max_relative_deviation_1_thread"] = max(abs(x - mean) / mean for x in one)
        rep = one[-1]                                                      # the largest size measured is the representative one
        py = out["python"]["us_per_term"]
        day = 1e6 * 86400
        out["extrapolation"] = dict(python_core_days=py * N_FULL / day, engine_core_days_1_thread=rep * N_FULL / day,
                                    engine_core_days_range_1_thread=[min(one) * N_FULL / day, max(one) * N_FULL / day],
                                    speedup_python_over_engine=py / rep,
                                    note="us per term x 1.2e10, the engine's value is that of the largest size measured (range: smallest and largest of the three sizes); "
                                         "extrapolated, not measured at the registered scale")
        if cores > 1:
            bestn = out["engine"][-1]["threads_%d" % cores]["us_per_term"]
            out["extrapolation"]["engine_hours_%d_threads" % cores] = bestn * N_FULL / 1e6 / 3600
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fmt(x, digits=3):
    return ("%." + str(digits) + "g") % x


def svg(doc):
    """Implements: protocol 7(D) (figure of the cost measurement).  The figure as an SVG text, a pure function of the measurement `doc`."""
    py = doc["python"]["us_per_term"]
    rows = doc["engine"]
    cores = doc["machine"]["cores"] or 1
    c1 = [r["threads_1"]["us_per_term"] for r in rows]
    ex = doc["extrapolation"]
    W, H = 880, 470
    # panel A: bars of microseconds per term; panel B: engine time per term at the three sizes
    ax0, ax1, ay0 = 70, 420, 150
    vmax = 16.0
    xs = lambda v: ax0 + (ax1 - ax0) * v / vmax
    best = c1[-1]                                                           # the largest size measured
    bars = [("Pure Python", py, "s1", "highprec.py, 20 000 terms"), ("C engine, 1 thread", best, "s2", "ref_engine.c, N = 10^5 – 10^7")]
    parts = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-labelledby="t d">' % (W, H, W, H))
    parts.append('<title id="t">Cost of the 128-bit reference value of U: pure Python against the compiled engine</title>')
    parts.append('<desc id="d">Time per term of U at 128 bits: pure Python %s microseconds, compiled engine on one thread %s microseconds (measured). Extrapolated to N = 1.2e10 terms: '
                 '%s and %s core-days.</desc>' % (_fmt(py), _fmt(best), _fmt(ex["python_core_days"]), _fmt(ex["engine_core_days_1_thread"])))
    parts.append('''<style>
:root{--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--grid:#dcdbd6;--s1:#2a78d6;--s2:#eb6834}
@media (prefers-color-scheme:dark){:root{--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#3a3a37;--s1:#3987e5;--s2:#d95926}}
text{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;fill:var(--ink)}
.sub{fill:var(--ink2);font-size:12px}.lab{font-size:13px}.val{font-size:13px;font-weight:600}.hd{font-size:15px;font-weight:600}.ttl{font-size:17px;font-weight:600}
.grid{stroke:var(--grid);stroke-width:1}.s1{fill:var(--s1)}.s2{fill:var(--s2)}.l2{stroke:var(--s2);stroke-width:2;fill:none}
</style>''')
    parts.append('<rect width="%d" height="%d" fill="var(--surface)"/>' % (W, H))
    parts.append('<text class="ttl" x="24" y="30">Reference value of U at 128 bits: compiled engine against pure Python</text>')
    parts.append('<text class="sub" x="24" y="50">Measured on %s, %d cores; lower is faster. Measured up to N = 10⁷; N = 1.2×10¹⁰ is extrapolated.</text>'
                 % (doc["machine"]["cpu"] or "this machine", cores))
    t2 = rows[-1].get("threads_2", {}).get("us_per_term") if cores >= 2 else None
    parts.append('<text class="sub" x="24" y="68">Throughput at N = 10⁷ (128-bit result): engine %s M terms/s on one thread%s; pure Python %s M terms/s (M = million).</text>'
                 % (_fmt(1.0 / best, 2), (", %s M on two threads" % _fmt(1.0 / t2, 2)) if t2 else "", _fmt(1.0 / py, 2)))
    # panel A
    parts.append('<text class="hd" x="24" y="92">Time per term (µs), one core</text>')
    for i in range(0, 5):
        v = i * 4
        x = xs(v)
        parts.append('<line class="grid" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/><text class="sub" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (x, ay0 - 24, x, ay0 + 84, x, ay0 + 102, v))
    for k, (name, v, cls, note) in enumerate(bars):
        y = ay0 - 16 + k * 56
        parts.append('<text class="lab" x="24" y="%d">%s</text>' % (y - 6, name))
        wbar = max(xs(v) - ax0, 2)
        parts.append('<path class="%s" d="M%d %d H%.1f a4 4 0 0 1 4 4 V%d a4 4 0 0 1 -4 4 H%d Z"/>' % (cls, ax0, y, ax0 + wbar - 4, y + 12, ax0))
        parts.append('<text class="val" x="%.1f" y="%d">%s</text>' % (ax0 + wbar + 8, y + 15, _fmt(v)))
    # panel B
    bx0, bx1, by0, by1 = 520, 840, 130, 250
    parts.append('<text class="hd" x="500" y="92">Compiled engine, one thread: time per term vs N</text>')
    step = 0.5 if max(c1) < 2.0 else 1.0
    ymax = math.ceil(max(c1) * 1.3 / step) * step
    for i in range(0, int(round(ymax / step)) + 1):
        v = i * step
        y = by1 - (by1 - by0) * v / ymax
        parts.append('<line class="grid" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text class="sub" x="%d" y="%.1f" text-anchor="end">%s</text>' % (bx0, y, bx1, y, bx0 - 6, y + 4, _fmt(v, 2)))
    pts = []
    for k, r in enumerate(rows):
        x = bx0 + 40 + k * ((bx1 - bx0 - 80) / max(len(rows) - 1, 1))
        v = r["threads_1"]["us_per_term"]
        y = by1 - (by1 - by0) * v / ymax
        pts.append((x, y, v, r["terms"]))
    parts.append('<polyline class="l2" points="%s"/>' % " ".join("%.1f,%.1f" % (x, y) for x, y, _, _ in pts))
    for x, y, v, n in pts:
        parts.append('<circle cx="%.1f" cy="%.1f" r="5" class="s2" stroke="var(--surface)" stroke-width="2"/>' % (x, y))
        parts.append('<text class="val" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x, y - 12, _fmt(v)))
        parts.append('<text class="sub" x="%.1f" y="%d" text-anchor="middle">N = 10<tspan baseline-shift="super" font-size="9">%d</tspan></text>' % (x, by1 + 20, round(math.log10(n))))
    parts.append('<text class="sub" x="%d" y="%d">Largest deviation from the mean over the three sizes: %.1f %%</text>' % (bx0, by1 + 42, 100 * doc["linearity_max_relative_deviation_1_thread"]))
    # extrapolation box
    parts.append('<text class="hd" x="24" y="330">Extrapolated to N = 1.2×10¹⁰ terms (one evaluation of U), not measured at that scale</text>')
    parts.append('<rect class="s1" x="24" y="344" width="14" height="14" rx="2"/><text class="lab" x="46" y="356">Pure Python, one core: %s core-days</text>' % _fmt(ex["python_core_days"]))
    parts.append('<rect class="s2" x="24" y="368" width="14" height="14" rx="2"/><text class="lab" x="46" y="380">Compiled engine, one core: %s core-days (%s hours); %s\u2013%s over the three sizes</text>'
                 % (_fmt(ex["engine_core_days_1_thread"]), _fmt(ex["engine_core_days_1_thread"] * 24, 3), _fmt(ex["engine_core_days_range_1_thread"][0], 2),
                    _fmt(ex["engine_core_days_range_1_thread"][1], 2)))
    key = "engine_hours_%d_threads" % cores
    if key in ex:
        parts.append('<text class="lab" x="46" y="404">All %d cores of this machine: %s hours; the work splits over terms, so more cores divide it further.</text>' % (cores, _fmt(ex[key])))
    parts.append('<text class="sub" x="24" y="%d">Speed-up of the engine over pure Python: %s×. Both give the same integers (checked at N = 10⁵ for U and U_mon).</text>' % (H - 36, _fmt(ex["speedup_python_over_engine"], 3)))
    parts.append('<text class="sub" x="24" y="%d">Source: results/engine_timing.json, written by code/scripts/measure_engine.py; figure drawn from that file.</text>' % (H - 16))
    parts.append('</svg>')
    return "\n".join(parts) + "\n"


def main(argv):
    if "--plot" in argv or "--check" in argv:
        doc = json.load(open(JSON_PATH, encoding="utf-8"))
        text = svg(doc)
        if "--check" in argv:
            ok = os.path.exists(SVG_PATH) and open(SVG_PATH, encoding="utf-8").read() == text
            print("engine_timing.svg: " + ("OK (drawn from results/engine_timing.json)" if ok else "DIFFERS"))
            return 0 if ok else 1
        open(SVG_PATH, "w", encoding="utf-8").write(text)
        print("wrote", os.path.normpath(SVG_PATH))
        return 0
    doc = measure()
    json.dump(doc, open(JSON_PATH, "w", encoding="utf-8"), indent=1)
    open(SVG_PATH, "w", encoding="utf-8").write(svg(doc))
    ex = doc["extrapolation"]
    print("pure Python %.2f us/term; compiled engine (1 thread) %s us/term at N = %s; linearity deviation %.1f%%; speed-up x%.1f"
          % (doc["python"]["us_per_term"], [round(r["threads_1"]["us_per_term"], 3) for r in doc["engine"]], [r["terms"] for r in doc["engine"]],
             100 * doc["linearity_max_relative_deviation_1_thread"], ex["speedup_python_over_engine"]))
    print("N = 1.2e10 (extrapolated): Python %.2f core-days, engine %.3f core-days; equal results at N = 1e5: %s"
          % (ex["python_core_days"], ex["engine_core_days_1_thread"], [e["identical"] for e in doc["equality_at_1e5"]]))
    return 0 if all(e["identical"] for e in doc["equality_at_1e5"]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
