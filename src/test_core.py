import numpy as np
from nb_core import *
rng = np.random.default_rng(0)
n = 2_000_000
X = rng.normal(size=(n, 3)); eta = 1/(1+np.exp(-(-1.5 + 1.2*X[:,0] + 0.8*X[:,1])))
y = (rng.random(n) < eta).astype(int); s = eta
t = np.array([0.05, 0.1, 0.2, 0.3, 0.5])
al, be = 0.8, 0.9
flip = np.where(y == 1, rng.random(n) > al, rng.random(n) > be)
yt = np.where(flip, 1 - y, y)
nb, nbt = net_benefit(y, s, t), net_benefit(yt, s, t)
a, q, pi = masses(y, s, t); b = q - a
print("pi", round(pi, 4))
print("empirical bias  ", np.round(nbt - nb, 5))
print("closed-form bias", np.round(bias_closed_form(a, b, al, be, t), 5))
c, ca, _ = corrected_nb(yt, s, t, al, be)
print("true NB      ", np.round(nb, 5)); print("corrected NB ", np.round(c, 5))
print("treat-all true", np.round(nb_treat_all(pi, t), 4), "corr", np.round(ca, 4))
# stratified: noise depends on score bin
edges = score_bins(s, 4); bk = np.digitize(s, edges)
alk = np.array([0.95, 0.85, 0.7, 0.9]); bek = np.array([0.97, 0.85, 0.75, 0.95])
flip2 = np.where(y == 1, rng.random(n) > alk[bk], rng.random(n) > bek[bk]); yt2 = np.where(flip2, 1 - y, y)
ab = estimate_alpha_beta_strat(y, yt2, s, edges)
cs, _, _ = corrected_nb_strat(yt2, s, t, ab, edges)
ag, bg = estimate_alpha_beta(y, yt2)
cg, _, _ = corrected_nb(yt2, s, t, ag, bg)
print("bin-noise: true", np.round(nb,4), "\n  global-corr", np.round(cg,4), "\n  strat-corr ", np.round(cs,4))
# bootstrap weights path equals plain path when W = ones
W = np.ones((1, 1000)); i = slice(0, 1000)
print("weights ok", np.allclose(corrected_nb(yt[i], s[i], t, al, be, W)[0][0], corrected_nb(yt[i], s[i], t, al, be)[0]))
