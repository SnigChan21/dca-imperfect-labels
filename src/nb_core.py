"""Net benefit under an imperfect reference standard.

Notation (per threshold t, w = t/(1-t), decision D = 1{s >= t}):
  a = P(D=1, Y=1)    true-positive mass          b = P(D=1, Y=0)  false-positive mass
  q = P(D=1) = a + b                              pi = P(Y=1)
  alpha = P(Ytilde=1 | Y=1)  (reference sensitivity)
  beta  = P(Ytilde=0 | Y=0)  (reference specificity)
Under class-conditional (non-differential) noise, Ytilde independent of D given Y:
  atilde = alpha*a + (1-beta)*b,      pitilde = alpha*pi + (1-beta)*(1-pi)
  NB = a - w*b,   NBtilde = atilde - w*(q - atilde)
  Bias(NB) = [(1-beta)*b - (1-alpha)*a] / (1-t)                         (Eq. bias)
Inversion (J = alpha + beta - 1 > 0):
  a = (atilde - (1-beta)*q) / J,      pi = (pitilde - (1-beta)) / J
"""
import numpy as np

DELTA = 0.10          # minimum Youden index J of the reference standard we invert
SMOOTH = 0.5          # Jeffreys-type pseudo-count when estimating alpha/beta


# ---------------------------------------------------------------- basic quantities
def _w(t):
    t = np.asarray(t, float)
    return t / (1.0 - t)


def masses(y, s, t, weights=None):
    """Return (a, q, pi) estimated from labels y (true or noisy), scores s, thresholds t.
    weights: optional (B, n) bootstrap count matrix -> arrays of shape (B, T)."""
    y = np.asarray(y, float)
    D = (np.asarray(s)[:, None] >= np.asarray(t)[None, :]).astype(float)       # (n, T)
    if weights is None:
        n = len(y)
        return (D * y[:, None]).sum(0) / n, D.sum(0) / n, y.mean()
    W = np.asarray(weights, float)
    n = W.sum(1, keepdims=True)                                                # (B, 1)
    return (W @ (D * y[:, None])) / n, (W @ D) / n, (W @ y)[:, None] / n


def nb_from_masses(a, q, t):
    return a - _w(t) * (q - a)


def nb_treat_all(pi, t):
    return pi - (1.0 - pi) * _w(t)


def net_benefit(y, s, t):
    a, q, _ = masses(y, s, t)
    return nb_from_masses(a, q, t)


def bias_closed_form(a, b, alpha, beta, t):
    """Eq. (bias): NBtilde - NB under class-conditional noise."""
    return ((1 - beta) * b - (1 - alpha) * a) / (1 - np.asarray(t, float))


# ---------------------------------------------------------------- correction
def invert(atil, q, pitil, alpha, beta, delta=DELTA):
    """Corrected (a, pi) with explicit regularisation and clipping rules.
    R1  J = alpha+beta-1 is floored at delta (flag returned) -> bounded variance.
    R2  pi clipped to [0, 1].
    R3  a clipped to the feasible box [max(0, q-(1-pi)), min(q, pi)], so that the implied
        TP, FP, FN, TN masses are all non-negative."""
    alpha, beta = np.asarray(alpha, float), np.asarray(beta, float)
    J = alpha + beta - 1.0
    flag = J < delta
    J = np.maximum(J, delta)
    pi_raw = (pitil - (1.0 - beta)) / J
    pi = np.clip(pi_raw, 0.0, 1.0)
    a_raw = (atil - (1.0 - beta) * q) / J
    a = np.clip(a_raw, np.maximum(0.0, q - (1.0 - pi)), np.minimum(q, pi))
    invert.last_clipped = (pi_raw != pi) | np.any(a_raw != a, axis=-1, keepdims=np.ndim(a_raw) > 1)
    return a, pi, flag


def corrected_nb(ytil, s, t, alpha, beta, weights=None, delta=DELTA):
    atil, q, pitil = masses(ytil, s, t, weights)
    a, pi, flag = invert(atil, q, pitil, alpha, beta, delta)
    return nb_from_masses(a, q, t), nb_treat_all(pi, t), flag


def estimate_alpha_beta(y_gold, y_noisy, smooth=SMOOTH):
    y_gold, y_noisy = np.asarray(y_gold), np.asarray(y_noisy)
    p, n = y_gold == 1, y_gold == 0
    alpha = ((y_noisy[p] == 1).sum() + smooth) / (p.sum() + 2 * smooth)
    beta = ((y_noisy[n] == 0).sum() + smooth) / (n.sum() + 2 * smooth)
    return float(alpha), float(beta)


# ---------------------------------------------------------------- score-stratified correction
def score_bins(s_ref, k=4):
    """Quantile bin edges from reference scores (interior edges only)."""
    return np.quantile(s_ref, np.linspace(0, 1, k + 1)[1:-1])


def estimate_alpha_beta_strat(y_gold, y_noisy, s, edges, smooth=SMOOTH):
    b = np.digitize(s, edges)
    out = []
    for k in range(len(edges) + 1):
        m = b == k
        out.append(estimate_alpha_beta(y_gold[m], y_noisy[m], smooth) if m.sum() else (1.0, 1.0))
    return np.array(out)                                      # (K, 2)


def corrected_nb_strat(ytil, s, t, ab_bins, edges, weights=None, delta=DELTA):
    """Apply the inversion separately inside score bins and add the corrected masses.
    Consistent when label noise depends on x only through (Y, score bin)."""
    s = np.asarray(s)
    bins = np.digitize(s, edges)
    a_tot, pi_tot, q_tot, flag_any = 0.0, 0.0, 0.0, False
    for k in range(len(edges) + 1):
        ind = (bins == k).astype(float)
        if weights is None:
            n = len(s)
            D = (s[:, None] >= np.asarray(t)[None, :]).astype(float) * ind[:, None]
            atil = (D * np.asarray(ytil, float)[:, None]).sum(0) / n
            q = D.sum(0) / n
            pk = ind.mean()
            pitil = (np.asarray(ytil, float) * ind).sum() / n
        else:
            W = np.asarray(weights, float); n = W.sum(1, keepdims=True)
            D = (s[:, None] >= np.asarray(t)[None, :]).astype(float) * ind[:, None]
            atil = (W @ (D * np.asarray(ytil, float)[:, None])) / n
            q = (W @ D) / n
            pk = (W @ ind)[:, None] / n
            pitil = (W @ (np.asarray(ytil, float) * ind))[:, None] / n
        al, be = ab_bins[k]
        J = max(al + be - 1.0, delta); flag_any |= (al + be - 1.0) < delta
        # inside bin k all masses are expressed as fractions of the full sample
        pik = np.clip((pitil - (1 - be) * pk) / J, 0.0, pk)
        ak = (atil - (1 - be) * q) / J
        ak = np.clip(ak, np.maximum(0.0, q - (pk - pik)), np.minimum(q, pik))
        a_tot = a_tot + ak; pi_tot = pi_tot + pik; q_tot = q_tot + q
    return nb_from_masses(a_tot, q_tot, t), nb_treat_all(pi_tot, t), flag_any


# ---------------------------------------------------------------- bootstrap helpers
def boot_weights(n, B, rng):
    """(B, n) multinomial bootstrap count matrix."""
    W = np.zeros((B, n))
    idx = rng.integers(0, n, size=(B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return W


def pct_ci(x, level=0.95):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return np.nanquantile(x, lo, axis=0), np.nanquantile(x, hi, axis=0)


# ---------------------------------------------------------------- two-phase imputation estimator
def _design(s, ytil, quad=True):
    l = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
    l = np.clip(l, -8, 8) / 4.0                                  # scaled logit of the model score
    cols = [np.ones_like(l), l, ytil, ytil * l]
    if quad:
        cols += [l ** 2, ytil * l ** 2]
    return np.column_stack(cols)


def wlogit_fit(X, y, W, lam=1.0, iters=30, tol=1e-8):
    """Ridge-penalised weighted logistic regression, Newton steps vectorised over the rows of W.
    X (m, p), y (m,), W (B, m) -> theta (B, p). The intercept is not penalised."""
    Bn, p = W.shape[0], X.shape[1]
    P = lam * np.eye(p); P[0, 0] = 0.0
    th = np.zeros((Bn, p))
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(th @ X.T)))                       # (B, m)
        g = (W * (y[None, :] - mu)) @ X - th @ P                 # (B, p)
        H = np.einsum("bm,mp,mq->bpq", W * mu * (1 - mu), X, X) + P
        step = np.linalg.solve(H, g[..., None])[..., 0]
        th = th + step
        if np.max(np.abs(step)) < tol:
            break
    return th


def imputed_nb(s, ytil, ygold, gold, t, weights=None, quad=True, lam=1.0):
    """Two-phase (validation-substudy) estimator. On the substudy, model P(Y=1 | Ytilde, score) by
    penalised logistic regression; elsewhere replace the label by its predicted probability; on the
    substudy keep the true label. Needs no class-conditional-noise assumption, only that the substudy
    is a random subsample and the imputation model is adequate."""
    s, ytil = np.asarray(s, float), np.asarray(ytil, float)
    W = np.ones((1, len(s))) if weights is None else np.asarray(weights, float)
    X = _design(s, ytil, quad)
    th = wlogit_fit(X[gold], np.asarray(ygold, float)[gold], W[:, gold], lam)
    ph = 1 / (1 + np.exp(-(th @ X.T)))                           # (B, n)
    ysoft = np.where(gold[None, :], np.asarray(ygold, float)[None, :], ph)
    n = W.sum(1, keepdims=True)
    D = (s[:, None] >= np.asarray(t)[None, :]).astype(float)
    a = np.einsum("bi,it,bi->bt", W, D, ysoft) / n
    q = (W @ D) / n
    pi = (W * ysoft).sum(1, keepdims=True) / n
    nb, nball = nb_from_masses(a, q, t), nb_treat_all(pi, t)
    return (nb[0], nball[0]) if weights is None else (nb, nball)
