"""Reaching-time bound (17) of Theorem 1 for the academic example, minimised over p3 and eps.
use_mstar=True  : decay constant m_star of Lemma 3 (the one used in the paper)
use_mstar=False : the simpler constant min(Gamma, eps*p3), for comparison"""
import math
import numpy as np
import final_nums as fn

b = 2 - 1j
def rate(Gam, e3, use_mstar=True):
    if Gam <= 0: return 0.0
    if not use_mstar: return min(Gam, e3)
    return Gam if Gam < 2 * e3 else 2 * math.sqrt(e3 * (Gam - e3))

def T_bound(k1, k2, e1, e2, D=0.0, d0=0.0, w0=0.0, use_mstar=True):
    kt1 = k1 * abs(b); kt2 = k2 * abs(b)
    nu0 = b * w0 + fn.eta0(e1, e2) + b * d0; rho = abs(e1); best = None
    for p3 in np.geomspace(0.02, 30, 300):
        p1 = 2 * kt2 - p3 * kt1
        if p1 <= p3 ** 2: continue
        V0 = p1 * rho + abs(nu0) ** 2 - 2 * p3 * rho ** -.5 * np.real(np.conj(e1) * nu0)
        lam = 0.5 * ((p1 + 1) + math.sqrt((p1 - 1) ** 2 + 4 * p3 ** 2))
        c1 = 1.001 * V0; x1 = math.sqrt(c1 / (p1 - p3 ** 2)); psib = fn.mu1 * x1 ** 2 + fn.mu2 * x1 ** 4
        h = max(abs(fn.eta0(e1, e2)), psib / .8); L = (2 / math.sqrt(5)) * h + psib + abs(b) * D
        K = 4.05 + x1 ** 2; G = p1 * kt1 - 2 * p3 * kt2
        for eps in np.linspace(.05, .95, 19):
            Gam = G - 2 * p3 * L - p1 * K * x1 - (3 * p3 * K * x1 + 2 * L) ** 2 / (4 * (1 - eps) * p3)
            m = rate(Gam, eps * p3, use_mstar)
            if m > 0:
                T = 2 * math.sqrt(lam * V0) / m
                if best is None or T < best: best = T
    return best

if __name__ == "__main__":
    e0 = (-2 - 1.5j, 4 + 2j)
    print("Theorem 1 bound, m_star      :", T_bound(50, 30, *e0))
    print("Theorem 1 bound, min(G, e p3):", T_bound(50, 30, *e0, use_mstar=False))
