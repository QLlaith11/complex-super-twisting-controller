#!/usr/bin/env bash
# Reproduces all tables and figures of the paper. Results are written to ./out
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/out" && cd "$ROOT/out"
export PYTHONPATH="$ROOT/code"
run() { echo "=== $1"; python3 "$ROOT/code/$1" 2>&1 | tee "log_${1%.py}.txt" | tail -n 25; }
python3 "$ROOT/tests/verify_paper_numbers.py"
python3 "$ROOT/tests/verify_formulas.py"
# academic example
run final_nums.py     # Table 1
run run_cmp.py        # Table 2, Proposition 1 check
run run_dist.py       # Table 3
run run_gain.py       # Table 4 (Theorem 1 gains)   -> gains.json
run env_run.py        # Table 4 (Theorem 2 gains)   -> env_gains.json
run figs.py           # Figure 1 (needs the two json files)
run lin_check.py      # Lemma 2 finite-difference check
run rcheck3.py        # Lemma 3 random test
run cert_lin.py       # remark on the linear term
# robot example
run rexp1.py          # Tables 5 and 6
run rexp2.py          # Table 7, offsets, gain phase, disturbance
run rcheck1.py        # constants of Proposition 2
run rcheck2.py        # envelope vs simulation
run rfig.py           # Figure 2
echo "Done. See ./out"
