# Super-twisting sliding modes for complex-valued nonlinear systems with matched disturbances

Code that reproduces every table and figure of the paper

> L. Alsheikh, *Super-twisting sliding modes for complex-valued nonlinear systems with matched disturbances*.

It contains the certificate computations (Theorem 1 and the envelope certificate of Theorem 2), the closed-loop
simulations (academic example and planar-robot path following), and the numerical checks of the lemmas.

## Requirements

Python 3.9 or newer with `numpy`, `scipy` and `matplotlib` (`pip install -r requirements.txt`).
No other dependencies. Everything runs on a laptop CPU.

## Quick checks (a few minutes in total)

```bash
python tests/verify_paper_numbers.py   # key numbers quoted in the paper
python tests/verify_formulas.py        # independent checks of the formulas
```

`verify_paper_numbers.py` recomputes Table 1 rows, the reaching-time bounds (Theorems 1 and 2), settling times,
the robot certificates, and random tests of Lemma 3 and of the robot constants, and compares them with the paper.
`verify_formulas.py` checks the algebra of the academic example (Delta, the internal dynamics, the bounds on psi),
the threshold of Remark 1, the inequality m_star >= min(Gamma, eps p3), agreement between the two certificate
implementations, and that the simulated settling times do not depend on the integration step.

## Full reproduction

```bash
bash run_all.sh        # writes all results and figures to ./out
```

| Script (in `code/`) | Reproduces |
|---|---|
| `final_nums.py`, `reach_time.py` | Table 1 (certificate rows, Theorem 1, including the disturbed case and the smallest certified gain with disturbance) and the reaching-time bounds of Section 5.2 |
| `run_cmp.py` | Table 2 (settling times at equal effective gain), vector-STA equivalence check (Proposition 1) |
| `run_dist.py` | Table 3 (academic example with disturbance) |
| `run_gain.py`, `env_run.py` | Table 4 (smallest certified gains, Theorems 1 and 2) |
| `figs.py` | Figure 1 |
| `cert_lin.py` | Remark on the linear term (certified gains with a proportional linear term) |
| `lin_check.py` | Finite-difference check of the Lyapunov derivative (Lemma 2, also with linear terms) |
| `rcheck3.py` | Random test of Lemma 3 including the constant `m_star` |
| `rexp1.py` | Robot: Table 5 (certificates) and Table 6 (smallest certified gains) |
| `rexp2.py` | Robot: Table 7 (laws at equal gain), offsets, gain-phase study, disturbed case |
| `rcheck1.py` | Robot: numerical check of the constants K and Lambda (Proposition 2) |
| `rcheck2.py` | Robot: envelope of Theorem 2 against simulated trajectories |
| `rfig.py` | Figure 2 |

Module files: `sim.py` (academic example simulator and control laws), `cert.py` and `final_nums.py`
(Theorem 1 certificate), `env.py` (envelope certificate, Theorem 2), `robot.py` (robot model, constants,
certificates), `robot_sim.py` (robot simulator), `robot_scan.py` (bisection on the gains).

## Conventions

* Integration: explicit Euler, step `1e-5` s, no smoothing of the sign function except a width `1e-8` in the
  integral term (to avoid division by zero). This is deliberate: Runge-Kutta stages smooth the discontinuity of
  the first-order law and hide its chattering.
* Gains are given as `|kappa_i|`; the effective gains of the paper are `kappa_tilde_i = |kappa_i| |b|`.
* All reported times are numerical observations for these systems; the certified bounds are in the
  `cert*`/`env*` outputs.

## Citation

See `CITATION.cff`. Please also cite the archived release (DOI) once available.

## License

MIT, see `LICENSE`.
