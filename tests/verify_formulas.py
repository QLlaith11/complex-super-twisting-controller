"""Independent checks of the formulas in the paper (run from the repository root, ~1 minute)."""
import os, sys, math, cmath
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import final_nums as fn, cert as cert_old, sim, robot, robot_sim
rng = np.random.default_rng(5)
ok = True
def report(name, good, info=""):
    global ok
    ok &= bool(good); print(("OK   " if good else "FAIL ") + name + (": " + info if info else ""))

# ---- A. academic example: algebra of Section 5.1 --------------------------------------
b = 2 - 1j
def f(e): return np.array([e[0]**2 + (4 + 1j) * e[0] + e[1], -2 * e[0] - e[1]])
g = np.array([2 - 1j, 1j]); a = lambda e: e[0]**2 + (4 + 1j) * e[0] + e[1]
gam0 = 4 + 1j + 1j / b; cpsi = -2j / b**2 - 2 - (1j / b) * (4 + 1j)
report("gamma0 modulus 4.050", abs(abs(gam0) - 4.050) < 1e-3, f"{abs(gam0):.4f}")
report("c_psi = -0.48-1.64j, |c_psi| = 1.709", abs(cpsi - (-0.48 - 1.64j)) < 1e-12 and abs(abs(cpsi) - 1.709) < 1e-3, f"{cpsi:.4f}, {abs(cpsi):.4f}")
report("|j/b| = 0.447 and Re(2/b) = 0.8", abs(abs(1j / b) - 0.4472) < 1e-3 and abs((2 / b).real - 0.8) < 1e-12)
w1 = w2 = w3 = 0.0
for _ in range(20000):
    e = np.array([rng.normal() + 1j * rng.normal(), rng.normal() + 1j * rng.normal()]) * rng.uniform(0.1, 4)
    u = rng.normal() + 1j * rng.normal(); sg = e[0]; eta2 = e[1] - (1j / b) * e[0]
    # Delta = a(eta + g sigma/b) - phi(eta), phi(eta) = eta2
    w1 = max(w1, abs((a(e) - eta2) - (sg**2 + gam0 * sg)))
    # eta2-dot independent of u and equal to -(2/b) eta2 + psi(sigma)
    ed = f(e) + g * u; eta2d = ed[1] - (1j / b) * ed[0]
    psi = cpsi * sg - (1j / b) * sg**2
    w2 = max(w2, abs(eta2d - (-(2 / b) * eta2 + psi)))
    # |psi| <= mu1 |sigma| + mu2 |sigma|^2 and |Delta| <= (4.05+|sigma|)|sigma|
    w3 = max(w3, abs(psi) - (1.709 * abs(sg) + 0.4472 * abs(sg)**2), abs(sg**2 + gam0 * sg) - (4.05 + abs(sg)) * abs(sg))
report("Delta formula", w1 < 1e-9, f"max error {w1:.1e}")
report("eta2-dot = -(2/b) eta2 + psi(sigma), independent of u", w2 < 1e-9, f"max error {w2:.1e}")
report("bounds |psi| <= mu1 x^2 + mu2 x^4 and |Delta| <= (4.05+|sigma|)|sigma|", w3 < 1e-9, f"max excess {w3:.1e}")

# ---- B. Remark 1 (threshold on the perturbation) ----------------------------------------
def G0max(kt1, kt2, L):
    A = kt1**2 + 2 * kt2 + 2 * L; best = -1e18; arg = None
    for p3 in np.geomspace(1e-3, 50, 40000):
        p1 = 2 * kt2 - p3 * kt1
        if p1 <= p3**2: continue
        val = 2 * kt1 * kt2 - p3 * A - L**2 / p3
        if val > best: best, arg = val, p3
    return best, arg
for kt1, kt2 in [(20, 12), (80, 48), (111.8, 67.08)]:
    lo, hi = 0.0, kt2
    for _ in range(80):
        m = (lo + hi) / 2
        if m * math.sqrt(kt1**2 + 2 * kt2 + 2 * m) < kt1 * kt2: lo = m
        else: hi = m
    Ls = lo
    gb, _ = G0max(kt1, kt2, 0.98 * Ls); ga, _ = G0max(kt1, kt2, 1.02 * Ls)
    report(f"Remark 1 threshold L*={Ls:.3f} (kt1={kt1}, kt2={kt2}): Gamma0>0 below, <0 above, L*<kt2", gb > 0 and ga < 0 and Ls < kt2, f"{gb:.2f} / {ga:.2f}")
big = []
for s in (1, 10, 100, 1000):
    kt1, kt2 = 20 * s, 12 * s; lo, hi = 0.0, kt2
    for _ in range(80):
        m = (lo + hi) / 2
        if m * math.sqrt(kt1**2 + 2 * kt2 + 2 * m) < kt1 * kt2: lo = m
        else: hi = m
    big.append(lo / kt2)
report("L*/kt2 tends to 1 as gains grow (ratio fixed)", big[-1] > big[0] and big[-1] > 0.99, ", ".join(f"{x:.4f}" for x in big))

# ---- C. m_star >= min(Gamma, eps p3) --------------------------------------------------
def mstar(G, e3): return G if G < 2 * e3 else 2 * math.sqrt(e3 * (G - e3))
bad = 0
for _ in range(100000):
    G = 10 ** rng.uniform(-3, 5); e3 = 10 ** rng.uniform(-3, 2)
    bad += mstar(G, e3) < min(G, e3) - 1e-12
report("m_star >= min(Gamma, eps p3) (1e5 random pairs)", bad == 0, f"{bad} violations")

# ---- D. the two certificate implementations agree ---------------------------------------
e0 = (-2 - 1.5j, 4 + 2j)
for k in (30, 50, 120):
    g1 = cert_old.cert(k, .6 * k, *e0)['Gam']; g2 = fn.cert(k, .6 * k, *e0)['Gam']
    report(f"cert.py vs final_nums.py at |k1|={k}", abs(g1 - g2) <= 0.01 * abs(g2), f"{g1:.4g} vs {g2:.4g}")

# ---- E. time-step convergence of the simulated settling times ---------------------------
res = []
for dt in (1e-5, 5e-6, 2e-6):
    s, U = sim.simulate('cSTA', 50, 30, e0[0], e0[1], 0.15, dt=dt); res.append(sim.settle(s, dt) * 1e3)
report("academic example: settling time vs step 1e-5, 5e-6, 2e-6 [ms]", max(res) - min(res) < 0.02 * res[0], ", ".join(f"{x:.2f}" for x in res))
res = []
for dt in (1e-5, 5e-6, 2e-6):
    r = robot_sim.sim_robot('cSTA', 40, 24, robot.P, 0.4 + 0.05j, 0j, 0.3, dt=dt); res.append(robot_sim.settle_sig(r) * 1e3)
report("robot: settling time vs step 1e-5, 5e-6, 2e-6 [ms]", max(res) - min(res) < 0.03 * res[0], ", ".join(f"{x:.2f}" for x in res))

print("\nALL FORMULA CHECKS PASSED" if ok else "\nSOME FORMULA CHECKS FAILED"); sys.exit(0 if ok else 1)
