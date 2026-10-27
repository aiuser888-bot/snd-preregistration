"""Section 12.5.4: the default dependence test of the raw QRNG bits on the environment class (pre-registered method, level and consequence).

Implements: protocol 12.5.4 (dependence test: chi-square homogeneity of 8-bit symbol frequencies across environment classes, Bonferroni over channels, smallest
detectable effect), 12.5.1 step 3 (entropy source characterisation before registration).
Verified by: tests/test_snd.py::test_entropy_dependence_test_size_and_power

What is here and what is not.  The minimum-entropy estimators of protocol 12.5.4 are taken from an external, published suite (NIST SP 800-90B) and are not
re-implemented.  This module implements the one statistical step the protocol fixes in advance: the test of whether the distribution of the raw output depends on
the environment class, and the statement of how large a dependence the sample could have detected.  A non-rejection is not evidence of independence; `detectable_effect`
says what was excluded.
"""
import numpy as np
from scipy import optimize, stats

MIN_EXPECTED = 5.0          # cells with a smaller expected count are merged (protocol 12.5.4)


def symbol_counts(bits):
    """Implements: protocol 12.5.4.  Frequencies (length 256) of the 8-bit symbols of a sequence of raw bits (values 0/1), consecutive groups of eight bits read
    most significant bit first; a final incomplete group is dropped."""
    b = np.asarray(bits, dtype=np.uint8).ravel()
    if b.size and (b.max() > 1):
        raise ValueError("bits must be 0 or 1")
    n = b.size // 8
    sym = np.packbits(b[: n * 8].reshape(n, 8), axis=1).ravel() if n else np.zeros(0, dtype=np.uint8)
    return np.bincount(sym, minlength=256)


def _merge_cells(counts):
    """Merge columns until every expected count is at least MIN_EXPECTED: the columns are sorted by total and the smallest are pooled into one cell."""
    c = np.asarray(counts, dtype=float)
    c = c[:, c.sum(axis=0) > 0]                             # symbols that never occur are not cells
    rows = c.sum(axis=1)
    N = rows.sum()
    cols = c.sum(axis=0)
    order = np.argsort(cols, kind="stable")
    need = MIN_EXPECTED * N / rows.min()                    # a column whose total is below this has a cell below the threshold in the smallest row
    k = 0
    pooled = 0.0
    while k < len(order) and (pooled < need or cols[order[k]] < need):
        pooled += cols[order[k]]
        k += 1
    if k <= 1:                                              # nothing to merge
        return c
    keep = np.setdiff1d(np.arange(c.shape[1]), order[:k])
    return np.column_stack([c[:, keep], c[:, order[:k]].sum(axis=1)])


def homogeneity_test(counts):
    """Implements: protocol 12.5.4.  Chi-square test that the symbol distribution is the same in every environment class.  counts: array (classes, 256) of symbol
    frequencies, at least two classes with data.  Returns dict(statistic, df, p_value, cells (after merging), n_total, effect_w = sqrt(statistic / n_total))."""
    c = np.asarray(counts, dtype=float)
    if c.ndim != 2 or c.shape[0] < 2:
        raise ValueError("counts must have shape (classes >= 2, symbols)")
    c = c[c.sum(axis=1) > 0]
    if c.shape[0] < 2:
        raise ValueError("at least two classes must contain data")
    m = _merge_cells(c)
    N = m.sum()
    E = np.outer(m.sum(axis=1), m.sum(axis=0)) / N
    stat = float(((m - E) ** 2 / E).sum())
    df = (m.shape[0] - 1) * (m.shape[1] - 1)
    return dict(statistic=stat, df=int(df), p_value=float(stats.chi2.sf(stat, df)) if df > 0 else 1.0, cells=int(m.shape[1]), n_total=float(N),
                effect_w=float(np.sqrt(stat / N)))


def bonferroni(pvalues, alpha=0.01):
    """Implements: protocol 12.5.4.  Family-wise level `alpha` over the tests (one per channel) by the Bonferroni correction: dict(alpha_each, rejected = indices with
    p <= alpha / m, any = whether at least one test rejects)."""
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        raise ValueError("no tests")
    a = alpha / p.size
    rej = [int(i) for i in np.flatnonzero(p <= a)]
    return dict(alpha_each=float(a), rejected=rej, any=bool(rej))


def detectable_effect(n_total, df, alpha_each, power=0.8):
    """Implements: protocol 12.5.4 (what a non-rejection excludes).  The smallest effect size w (w^2 = sum (p_ij - p_i p_j)^2 / (p_i p_j) over the cells) that the
    chi-square test with `df` degrees of freedom at level `alpha_each` detects with probability `power` when `n_total` symbols are observed (non-central chi-square)."""
    crit = stats.chi2.isf(alpha_each, df)
    lam = optimize.brentq(lambda l: stats.ncx2.sf(crit, df, l) - power, 1e-9, 1e6)
    return float(np.sqrt(lam / n_total))
