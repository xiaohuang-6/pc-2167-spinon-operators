#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python flags
if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ -n "${PYTHONOPTIMIZE:-}" ]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is forbidden." >&2
  exit 2
fi
for arg in "$@"; do
  if [ "$arg" = "-O" ] || [ "$arg" = "-OO" ]; then
    echo "ERROR: Optimized Python mode ($arg) is forbidden." >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/8] Refuse python3 -O and PYTHONOPTIMIZE=1 check ==="
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_2.py >/dev/null 2>&1
RC_OPT=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_OPT" -ne 2 ]; then
  echo "ERROR: Scripts did not refuse -O ($RC_O) or PYTHONOPTIMIZE=1 ($RC_OPT) with exit 2!" >&2
  exit 1
fi
echo "REFUSE_OPT_OK rc_O=$RC_O rc_OPT=$RC_OPT"

echo "=== [2/8] Theorem 1 (Monodromy proof + polar fields L=0..8 + 80-dps Arb) ==="
python3 -B scripts/prove_theorem_1.py

echo "=== [3/8] Theorem 2 (Fused Yangian R-matrix G_mu=R_rev + 2/3/4-run + 80-dps Arb) ==="
python3 -B scripts/prove_theorem_2.py

echo "=== [4/8] Theorem 3 (Shifted-CCR gl(2) + energy shift + Yangian braiding defect) ==="
python3 -B scripts/prove_theorem_3.py

echo "=== [5/8] Theorem 4 (No-go obstructions + gauge classification + 2-spinon locality) ==="
python3 -B scripts/prove_theorem_4.py

echo "=== [6/8] Theorem 5 & ISO C++17 -Werror cross-check (N=2..16 TS97 + R_rev + L=7) ==="
python3 -B scripts/prove_theorem_5.py
make -s clean && make -s all
./cpp/cross_check data/cpp_crosscheck.json
rm -f cpp/cross_check

echo "=== [7/8] Dynamic primary-source audit + 33 adversarial tamper tests ==="
python3 -B scripts/audit_literature.py
python3 -B scripts/tamper_tests.py

echo "=== [8/8] Manifest verification + hygiene check ==="
python3 -B scripts/build_manifest.py verify
python3 -B scripts/check_hygiene.py

echo "VERIFY_SH_PASS"
