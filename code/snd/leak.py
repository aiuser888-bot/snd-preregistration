"""Section 12: leakage sensitivity.  Angle-mechanism leakage -> bias beta -> type-I curve e_I(beta), worst-phase coverage under bias,
the environment-projected leakage statistic U_mon (exact randomization test), the seed-channel quantities of Lemma 5, the information content of an
effect (Lemma 6) and the false-alarm rate of the reproduction rule.

Implements: protocol 12.1 (Lemma 3), 12.2 (Lemma 4), 12.5.3 (Lemma 5), 12.5.6 (Lemma 6), 10 (reproduction rule).
Verified by: tests/test_snd.py::test_leak_curves, test_leak_cauchy_schwarz_and_exact_bias, test_u_mon_exact_size_and_unbiasedness, test_lemma5_*, test_a1_does_not_imply_the_null_and_lemma5_extends_to_h1,
test_lemma6_effect_and_leak_give_the_same_joint_law, test_lemma6_information_of_the_effect, test_reproduction_rule_false_alarm
"""
import numpy as np
from scipy import stats

CHI2_2_95 = float(stats.chi2.ppf(0.95, 2))  # 5.991464547...


def type1_of_beta(beta, level=0.05):
    """Implements: protocol 12.1 Lemma 3(b).  Lambda ~ ncx2(2, beta^2) under bias beta = |E[U|G]| / sqrt(V); type-I = P(Lambda > chi2_{2,1-level})."""
    return stats.ncx2.sf(stats.chi2.ppf(1 - level, 2), 2, np.asarray(beta, float) ** 2)


def beta_of_B(ft, q):
    """Implements: protocol 12.1 Lemma 3(a).  Exact conditional bias E[U|G] = sum f~ q (f~ is x-measurable).  Returns (beta = |B| / sqrt(V), omega in [0,1], q_rms)."""
    K, L = ft.shape
    B = (ft * q).sum()
    V = L / (2.0 * (L - 1)) * (ft ** 2).sum()
    qrms = np.sqrt((np.abs(q) ** 2).mean())
    dmax = beta_max(K * L, qrms, L)
    d = abs(B) / np.sqrt(V)
    return d, (d / dmax if dmax > 0 else 0.0), qrms


def beta_max(N, q_rms, L):
    """Implements: protocol 12.1 Lemma 3(a).  Cauchy-Schwarz: |E[U|G]| / sqrt(V) <= sqrt(2(L-1)N/L) * q_rms  (equality iff q is proportional to f~)."""
    return np.sqrt(2.0 * (L - 1) * N / L) * q_rms


def q_rms_for_beta(beta, N, L, omega=1.0):
    """Implements: protocol 12.1 (conversion to experiment scale).  Inverse of beta = omega * beta_max: the rms angle tilt that produces normalised bias beta."""
    return beta / (omega * np.sqrt(2.0 * (L - 1) * N / L))


def coverage_worst_phase(nu, beta, xs, ucb):
    """Implements: protocol 12.1 Lemma 3(c).  Coverage of UCB >= r under bias: x_hat ~ Rice(|nu e^{i phi} + beta e^{i psi}|); the worst phase gives |nu - beta|."""
    xmin = xs[np.argmax(ucb >= nu)]
    return float(stats.ncx2.sf(xmin ** 2, 2, (nu - beta) ** 2))


def coverage_min_over_nu(beta, xs, ucb, nus=None):
    """Implements: protocol 12.1 Lemma 3(c), c_min(beta) = min over nu in [0,15] of the worst-phase coverage."""
    nus = np.arange(0.0, 15.0001, 0.005) if nus is None else nus   # table valid for xhat<=18 (nu<=15)
    c = np.array([coverage_worst_phase(n, beta, xs, ucb) for n in nus])
    i = int(c.argmin())
    return float(c[i]), float(nus[i])


def u_mon(ft, theta, cls, ncls):
    """Implements: protocol 12.2 Lemma 4 (definition of U_mon).  sum_i f~_i * qhat_{c(i)}, qhat_c = class mean of e^{i theta}
    = sum_c F_c Q_c / n_c with F_c = sum_{i in c} f~_i (constants given x and the classes), Q_c = sum_{i in c} e^{i theta_i}."""
    c = cls.ravel()
    n = np.bincount(c, minlength=ncls).astype(float)
    F = np.bincount(c, weights=ft.ravel(), minlength=ncls)
    z = np.exp(1j * theta).ravel()
    Q = np.bincount(c, weights=z.real, minlength=ncls) + 1j * np.bincount(c, weights=z.imag, minlength=ncls)
    ok = n > 0
    return (F[ok] * Q[ok] / n[ok]).sum()


# ---- Section 12.5.3 / Lemma 5: the seed is the only random input of theta -------------------------------------------
def chi2_divergence(p_g, p0=None):
    """Implements: protocol 12.5.3 (setting).  D_G = E_0[(l-1)^2] = sum_s p0(s) (p_g(s)/p0(s) - 1)^2 on a finite seed space (p0 uniform if None)."""
    p_g = np.asarray(p_g, float)
    p0 = np.full(p_g.shape, 1.0 / p_g.size) if p0 is None else np.asarray(p0, float)
    return float((p0 * (p_g / p0 - 1.0) ** 2).sum())


def beta_ub_from_D(D):
    """Implements: protocol 12.5.3 Lemma 5(b).  beta = |E_G U - E_0 U| / sqrt(V) <= sqrt(D)  (equality iff l-1 is proportional to Re(conj(w) U), w = B/|B|).
    E_0 U = 0 under H0; under H1 the bound holds with sqrt(V) replaced by the standard deviation of Re(conj(w) U) under the design law."""
    return float(np.sqrt(D))


def size_ub_from_D(D, level=0.05):
    """Implements: protocol 12.5.3 Lemma 5(c).  P_G(reject) <= level + TV <= level + sqrt(D)/2   (the test is exact at `level` under the design law)."""
    return float(level + 0.5 * np.sqrt(D))


def devices_D(D1, n_dev):
    """Implements: protocol 12.5.3 Lemma 5(e).  Independent seeds given G: chi2 divergence of the product law, (1 + D1)^n - 1."""
    return float(np.expm1(n_dev * np.log1p(D1)))


def hash_D_bound(h2_bits, lam=128):
    """Implements: protocol 12.5.3 Lemma 5(e)(f).  E_h D_out = (2^lam - 1) CP(R|G) <= 2^(lam - H2(R|G)) for h drawn from a 2-universal family (SHA-256 is *modelled* so, ideal (H))."""
    return float(2.0 ** (lam - h2_bits))


def seed_entropy_ok(raw_bits, h_min_per_bit, lam=128, margin=32):
    """Implements: protocol 12.5.1 step 3 and Lemma 5(f).  Registered requirement: conservative min-entropy estimate x length >= lam + margin (min-entropy <= collision entropy)."""
    return raw_bits * h_min_per_bit >= lam + margin


def best_of_k_size(k, level=0.05):
    """Implements: protocol 12.5.3 Lemma 5(d).  Using the best of k independent draws (given G) raises the size to 1 - (1 - level)^k."""
    return float(1.0 - (1.0 - level) ** k)


def retry_size_ub(f, level=0.05):
    """Implements: protocol 12.5.3 Lemma 5(d').  Re-drawing the seed after a theta-only check fails (first passing draw) gives law P_0(.|pass); size <= level / (1 - f)."""
    return float(level / (1.0 - f))


def coverage_loss_ub_from_D(D):
    """Implements: protocol 12.5.3 Lemma 5(c).  Given the response schedule the coverage event is a function of the seed, so a seed law with chi-square divergence D
    lowers the coverage by at most TV <= sqrt(D)/2, under H0 and under H1."""
    return float(0.5 * np.sqrt(D))


# ---- Section 12.5.6 / Lemma 6 and section 10: what an effect and a leak have in common, and what one reproduction is worth ------------
def effect_information(nu):
    """Implements: protocol 12.5.6 Lemma 6(b).  Law of the seed given the sealed x when an effect nu = r sqrt(V) is present and the seed is drawn uniformly:
    (chi-square divergence from uniform, relative entropy in nat) = (e^{nu^2} - 1, nu^2 / 2), first-order large-sample values.  A leak that produces the
    same joint law of (x, seed) must make the draw of the seed depend on x to the same degree."""
    return float(np.expm1(nu ** 2)), 0.5 * float(nu) ** 2


def reproduction_false_alarm(level=0.05):
    """Implements: protocol 10 (wording and strength of evidence).  Under H0, A1 and the large-sample limit: probability that the original run rejects and one
    reproduction satisfies (i) p_rep <= level and (ii) |mu_rep - mu_orig|^2 / (s_rep^2 + s_orig^2) <= chi2_{2,1-level}, for equal V.
    Returns (probability, conditional probability of (ii) given two false rejections, equivalent one-sided normal deviate)."""
    from scipy import integrate
    q = -2.0 * np.log(level); c = np.sqrt(q)

    def close(x, y):                                               # P(|x e^{ia} - y e^{ib}|^2 / 2 <= q) for a uniform phase difference
        a = (x * x + y * y - 2 * q) / (2 * x * y)
        return 1.0 if a <= -1 else 0.0 if a >= 1 else float(np.arccos(a) / np.pi)
    val, _ = integrate.dblquad(lambda y, x: x * np.exp(-x * x / 2) * y * np.exp(-y * y / 2) * close(x, y), c, 12.0, c, 12.0, epsabs=1e-9)
    return float(val), float(val / level ** 2), float(stats.norm.isf(val))
