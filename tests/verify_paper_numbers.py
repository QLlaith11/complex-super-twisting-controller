"""Quick regression test: recomputes the key numbers quoted in the paper and checks them.
Run from the repository root:  python tests/verify_paper_numbers.py   (about 1-2 minutes)"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import final_nums as fn, env, sim, robot, robot_sim, reach_time

def close(name, val, ref, rel=0.02):
    ok = abs(val - ref) <= rel * abs(ref)
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {val:.5g} (paper {ref:.5g})")
    return ok

ok = True
e0 = (-2 - 1.5j, 4 + 2j)
D = 1.5 * math.sqrt(149)

# ---- academic example, Table 1 ----
c = fn.cert(50, 30, *e0)
ok &= close("Table 1 row 1: Gamma_1/2", c['Gam'], 7.39e3)
ok &= close("Table 1 row 1: x1", c['x1'], 1.632)
ok &= close("Table 1 row 1: L", c['L'], 16.35)
c2 = fn.cert(50, 30, e0[0] * 2, e0[1] * 2)
print("OK  " if c2['Gam'] < 0 else "FAIL", "Table 1 row 2 (doubled state) fails the certificate:", c2['Gam'])
ok &= c2['Gam'] < 0
c3 = fn.cert(150, 90, *e0, D=D, d0=1.5j)
ok &= close("Table 1 row 3: Gamma_1/2", c3['Gam'], 7.29e4)
c4 = fn.cert(50, 30, *e0, D=D, d0=1.5j)
ok &= c4['Gam'] < 0
print("OK  " if c4['Gam'] < 0 else "FAIL", "Table 1 row 4 (disturbed, 50/30) fails the certificate:", c4['Gam'])

# ---- envelope reaching-time bound (Theorem 2) ----
en = env.env_cert(50, 30, *e0)
ok &= close("Theorem 2 reaching-time bound [s]", en['T'], 1.80, rel=0.03)


# ---- reaching-time bounds quoted in Sections 5.1-5.2 ----
T1 = reach_time.T_bound(50, 30, *e0); T0 = reach_time.T_bound(50, 30, *e0, use_mstar=False)
ok &= close("Theorem 1 reaching-time bound with m_star [s]", T1, 3.17, rel=0.02)
ratio = T0 / T1
print("OK  " if 50 < ratio < 200 else "FAIL", f"simpler constant gives a bound {ratio:.0f} times larger (paper: about two orders of magnitude)")
ok &= 50 < ratio < 200
ok &= close("bound / observed settling time (Theorem 1) ~ 90", T1 / 0.03514, 90, rel=0.05)
ok &= close("bound / observed settling time (Theorem 2) ~ 51", en['T'] / 0.03514, 51, rel=0.05)

# ---- simulation: settling time 35 ms (Table 2, |sigma(0)|=2.5) ----
s, U = sim.simulate('cSTA', 50, 30, e0[0], e0[1], 0.15)
ok &= close("settling time, complex STA [ms]", sim.settle(s, 1e-5) * 1e3, 35.1, rel=0.01)

# ---- robot example ----
P = robot.P
for tag, p0, Dd, d0, gam in [("A", 0.4 + 0.05j, 0.0, 0.0, 4886), ("B", 0.2 + 0.1j, 0.0, 0.0, 1253), ("C", 0.4 + 0.05j, 2.0, 0.5j, 4134)]:
    e_, s_, nu_ = robot.init(P, p0, 0j, 0.0, d0)
    cc = robot.cert_const(40, 24, P, e_, s_, nu_, D=Dd)
    ok &= close(f"robot case {tag}: Gamma_1/2", cc['Gam'], gam, rel=0.03)
e_, s_, nu_ = robot.init(P, 0.4 + 0.05j, 0j)
ok &= close("robot Theorem 2 bound, case A [s]", robot.env_cert(40, 24, P, e_, s_, nu_)['T'], 0.60, rel=0.03)
r = robot_sim.sim_robot('cSTA', 40, 24, P, 0.4 + 0.05j, 0j, 0.3)
ok &= close("robot settling time, complex STA [ms]", robot_sim.settle_sig(r) * 1e3, 17.2, rel=0.02)


# ---- gain of the sharper decay constant on the robot (Remark after Lemma 3) ----
for tag, p0_ in [("A", 0.4 + 0.05j), ("B", 0.2 + 0.1j)]:
    e_, s_, nu_ = robot.init(P, p0_, 0j)
    r_ = robot.Tconst(40, 24, P, e_, s_, nu_, use_mstar=False) / robot.Tconst(40, 24, P, e_, s_, nu_)
    print("OK  " if 40 < r_ < 110 else "FAIL", f"robot case {tag}: simpler constant gives a bound {r_:.0f} times larger (paper: factor 50 to 100)")
    ok &= 40 < r_ < 110

# ---- Lemma 3 and robot constants (small random tests) ----
rng = np.random.default_rng(3)
def mstar(G, e3): return G if G < 2 * e3 else 2 * math.sqrt(e3 * (G - e3))
def Vdot(s, nu, Dl, th, kt1, kt2, p1, p3):
    sg = s / abs(s); x = abs(s) ** .5; y = abs(nu); chi = np.real(np.conj(sg) * nu); G = p1 * kt1 - 2 * p3 * kt2
    return (-G * x - p3 / x * (2 * y ** 2 - chi ** 2) + p1 * np.real(np.conj(sg) * Dl) + 2 * np.real(np.conj(nu) * th)
            - 2 * p3 * x * np.real(np.conj(sg) * th) - 2 * p3 / x * (np.real(Dl * np.conj(nu)) - .5 * chi * np.real(np.conj(sg) * Dl)))
viol = 0; n = 0
while n < 20000:
    kt1 = rng.uniform(1, 200); kt2 = rng.uniform(.3, 1) * kt1 * rng.uniform(.3, 1.5)
    p3 = rng.uniform(.02, 1) * min(kt2, 10); p1 = 2 * kt2 - p3 * kt1
    if p1 <= p3 ** 2: continue
    x1 = rng.uniform(.3, 4); K = rng.uniform(0, 10); L = rng.uniform(0, .5 * kt2); eps = rng.uniform(.05, .95)
    G = p1 * kt1 - 2 * p3 * kt2
    Gam = G - 2 * p3 * L - p1 * K * x1 - (3 * p3 * K * x1 + 2 * L) ** 2 / (4 * (1 - eps) * p3)
    if Gam <= 0: continue
    m = mstar(Gam, eps * p3)
    for _ in range(100):
        rho = x1 ** 2 * rng.uniform(0.001, 1); s = rho * np.exp(1j * rng.uniform(0, 6.3))
        nu = rng.uniform(0, 5) * np.exp(1j * rng.uniform(0, 6.3))
        Dl = K * rho * np.exp(1j * rng.uniform(0, 6.3)); th = L * np.exp(1j * rng.uniform(0, 6.3))
        vd = Vdot(s, nu, Dl, th, kt1, kt2, p1, p3); x = abs(s) ** .5; y = abs(nu)
        b14 = -Gam * x - eps * p3 * y ** 2 / x; b16 = -m * math.sqrt(x * x + y * y)
        viol += (vd > b14 + 1e-9 * abs(b14)) + (vd > b16 + 1e-9 * abs(b16)); n += 1
print("OK  " if viol == 0 else "FAIL", f"Lemma 3 (14) and (16): {viol} violations in {n} random tests")
ok &= viol == 0

import cmath
worstD = worstd = 0
for _ in range(5000):
    h = rng.uniform(0, 1.0); rho = rng.uniform(0.01, 3.0)
    e = h * cmath.exp(1j * rng.uniform(0, 6.3)); rr = P['R'] * cmath.exp(1j * rng.uniform(0, 6.3)); sg = rho * cmath.exp(1j * rng.uniform(0, 6.3))
    vm = 1j * P['om'] * rr - P['lam'] * e
    Dl = robot.a_fun(e + rr, vm + sg, rr, P) - robot.phi(e, rr, P)
    ed = sg - P['lam'] * e; rd = 1j * P['om'] * rr; hh = 1e-6
    dl = (robot.phi(e + hh * ed, rr + hh * rd, P) - robot.phi(e - hh * ed, rr - hh * rd, P)) / (2 * hh)
    worstD = max(worstD, abs(Dl) / (rho * robot.Kfun(rho, h, P))); worstd = max(worstd, abs(dl) / robot.Lam(h, rho, P))
good = worstD <= 1 and worstd <= 1
print("OK  " if good else "FAIL", f"robot constants: max|Delta|/(K|sigma|)={worstD:.2f}, max|delta|/Lambda={worstd:.2f} (both must be <= 1)")
ok &= good

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
