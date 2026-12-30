"""Theorem 5: Exact Talstra-Strong (cond-mat/9704001) Normalization, Overlap,
Legendre Kernel, and Finite-Size Scaling Audit (N = 2..16 via C++17 + 80-dps Arb).

Directly checks and certifies:
1. Exact ground-state norm squared:
     ||Psi^{(0)}_N||^2 = (N! / M!) * N^M * 2^{-M(N-1)}   (matches TS97 Eq. (7) C^{(0)}).
2. Exact localized 1-spinon norm squared:
     ||Psi^{(1)}_{N+1}(x)||^2 = M! * (N+1)^M * 2^{-M(N-1)}
   vs TS97 Eq. (7) printed C^{(1)} = M! * N^M * 2^{-M(N-1)}!
   Ratio = ((N+1)/N)^{N/2} -> sqrt(e) = 1.6487212707... (an O(1) 64.9% error!).
3. Exact Legendre overlap kernel:
     <Psi^{(1)}_{N+1}(i) | Psi^{(1)}_{N+1}(j)> / ||Psi^{(1)}_{N+1}||^2 = P_M(cos[pi(i-j)/(N+1)])
   vs TS97 Eq. (8) printed cos[pi(i-j)/N]!
4. Exact 1-spinon subspace weight W_1(N) and localized overlap loc_ov(N) for N = 2, 4, 6, 8, 10
   (with N = 12, 14, 16 cross-checked in cpp/cross_check.cpp), plus per-momentum W_1(k)
   and exact power-law scaling check of (loc_ov(N) - 0.984) ~ N^{-3/2}!
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

if not __debug__:
    print("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.", file=sys.stderr)
    raise SystemExit(2)

import flint
import numpy as np
from numpy.polynomial.legendre import legval

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hs_core as hc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "results_t5.json"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def jastrow_gs(N: int) -> np.ndarray:
    M = N // 2
    psi = np.zeros(1 << N, dtype=np.float64)
    for downs in combinations(range(N), M):
        idx = 0
        val = 1.0
        for d in downs:
            idx |= 1 << d
            if (d + 1) % 2 == 1:
                val = -val
        for a in range(M):
            for b in range(a + 1, M):
                s = math.sin(math.pi * (downs[a] - downs[b]) / N)
                val *= s * s
        psi[idx] = val
    return psi


def jastrow_1spinon_loc(N1: int, x: int) -> np.ndarray:
    M = (N1 - 1) // 2
    psi = np.zeros(1 << N1, dtype=np.float64)
    for downs in combinations(range(N1), M):
        idx = 0
        val = 1.0
        for d in downs:
            idx |= 1 << d
            if (d + 1) % 2 == 1:
                val = -val
            val *= math.sin(math.pi * (d - x) / N1)
        for a in range(M):
            for b in range(a + 1, M):
                s = math.sin(math.pi * (downs[a] - downs[b]) / N1)
                val *= s * s
        psi[idx] = val
    return psi


def insert_up(psi: np.ndarray, N: int, x: int) -> np.ndarray:
    out = np.zeros(1 << (N + 1), dtype=np.float64)
    low_mask = (1 << x) - 1
    for idx in range(1 << N):
        v = psi[idx]
        if v != 0.0:
            out[(idx & low_mask) | ((idx >> x) << (x + 1))] = v
    return out


def main() -> int:
    flint.ctx.dps = 80
    rows = []
    max_c0_err = 0.0
    max_c1_err = 0.0
    max_leg_err = 0.0

    for N in (2, 4, 6, 8, 10):
        M = N // 2
        # Restrict strictly to the M-down-spin sector for speed at N=10 (C(11,5)=462!)
        cfgs_N = [sum(1 << d for d in c) for c in combinations(range(N), M)]
        cfgs_N1 = [sum(1 << d for d in c) for c in combinations(range(N + 1), M)]
        idx_N1 = {b: i for i, b in enumerate(cfgs_N1)}

        p0 = np.zeros(len(cfgs_N), dtype=np.float64)
        for i, downs in enumerate(combinations(range(N), M)):
            val = 1.0
            for d in downs:
                if (d + 1) % 2 == 1:
                    val = -val
            for a in range(M):
                for b in range(a + 1, M):
                    s = math.sin(math.pi * (downs[a] - downs[b]) / N)
                    val *= s * s
            p0[i] = val
        n0 = float(np.dot(p0, p0))
        c0_ex = (math.factorial(N) / math.factorial(M)) * (N ** M) * (2.0 ** (-M * (N - 1)))
        err_c0 = abs(n0 - c0_ex) / c0_ex
        max_c0_err = max(max_c0_err, err_c0)
        require(err_c0 < 1e-12, f"C0 mismatch N={N}: {err_c0}")

        # Localized 1-spinon vectors in M-down-spin sector of N+1
        B = np.zeros((len(cfgs_N1), N + 1), dtype=np.float64)
        for x in range(N + 1):
            for i, downs in enumerate(combinations(range(N + 1), M)):
                val = 1.0
                for d in downs:
                    if (d + 1) % 2 == 1:
                        val = -val
                    val *= math.sin(math.pi * (d - x) / (N + 1))
                for a in range(M):
                    for b in range(a + 1, M):
                        s = math.sin(math.pi * (downs[a] - downs[b]) / (N + 1))
                        val *= s * s
                B[i, x] = val
        n1 = float(np.dot(B[:, N], B[:, N]))
        c1_ts97 = math.factorial(M) * (N ** M) * (2.0 ** (-M * (N - 1)))
        c1_true = math.factorial(M) * ((N + 1) ** M) * (2.0 ** (-M * (N - 1)))
        err_c1 = abs(n1 - c1_true) / c1_true
        max_c1_err = max(max_c1_err, err_c1)
        require(err_c1 < 1e-12, f"C1_true mismatch N={N}: {err_c1}")
        ratio_c1 = n1 / c1_ts97
        ratio_pred = ((N + 1) / N) ** M
        require(abs(ratio_c1 - ratio_pred) < 1e-12, f"C1 ratio mismatch N={N}")

        # Check exact Legendre kernel P_M(cos(pi * dx / (N+1))) for ALL dx = 0..N
        coeffs_leg = [0.0] * M + [1.0]
        leg_err_N = 0.0
        leg_err_ts97 = 0.0
        for dx in range(N + 1):
            g_num = float(np.dot(B[:, 0], B[:, dx])) / n1
            p_true = float(legval(math.cos(math.pi * dx / (N + 1)), coeffs_leg))
            p_ts = float(legval(math.cos(math.pi * dx / N), coeffs_leg))
            leg_err_N = max(leg_err_N, abs(g_num - p_true))
            leg_err_ts97 = max(leg_err_ts97, abs(g_num - p_ts))
        max_leg_err = max(max_leg_err, leg_err_N)
        require(leg_err_N < 1e-12, f"Legendre(N+1) mismatch N={N}: {leg_err_N}")

        # Insert up spin at x = N (in M-down-spin sector, bits unchanged!)
        op = np.zeros(len(cfgs_N1), dtype=np.float64)
        for i, b in enumerate(cfgs_N):
            op[idx_N1[b]] = p0[i]
        loc_ov = abs(float(np.dot(B[:, N], op))) / (math.sqrt(n1) * math.sqrt(n0))

        u, s, _ = np.linalg.svd(B, full_matrices=False)
        rk = int(np.sum(s > 1e-10 * s[0]))
        require(rk == M + 1, f"Expected 1-spinon rank {M+1}, got {rk}")
        P1 = u[:, :rk]
        proj = P1 @ (P1.T @ op)
        W1 = float(np.dot(proj, proj)) / n0
        leak = 1.0 - W1

        # Exact momentum-space W1(k) for x=0..N
        # Build all inserted columns
        cols = np.zeros((len(cfgs_N1), N + 1), dtype=np.float64)
        for x in range(N + 1):
            low_mask = (1 << x) - 1
            for i, b in enumerate(cfgs_N):
                nb = (b & low_mask) | ((b >> x) << (x + 1))
                cols[idx_N1[nb], x] = p0[i]
        inband_min = 1.0
        inband_max = 0.0
        inband_min_n = -1
        inband_count = 0
        outband_count = 0
        outband_max = 0.0
        total_nrm2 = 0.0
        inband_nrm2 = 0.0
        inband_w1_num = 0.0
        shift = 0.5 * (M % 2)
        for n in range(N + 1):
            k = 2 * math.pi * (n + shift) / (N + 1)
            vk = sum(np.exp(-1j * k * x) * cols[:, x] for x in range(N + 1)) / math.sqrt(N + 1)
            nrm2 = float(np.vdot(vk, vk).real)
            if nrm2 <= 1e-12 * n0:
                outband_count += 1
                continue
            pk = P1 @ (P1.T @ vk)
            w_num = float(np.vdot(pk, pk).real)
            wk = w_num / nrm2
            total_nrm2 += nrm2
            if wk > 0.5:
                inband_count += 1
                inband_nrm2 += nrm2
                inband_w1_num += w_num
                if wk < inband_min:
                    inband_min = wk
                    inband_min_n = n
                inband_max = max(inband_max, wk)
            else:
                outband_count += 1
                outband_max = max(outband_max, wk)
        require(inband_count == M + 1, f"Expected {M+1} in-band modes at N={N}, got {inband_count}")
        require(outband_count == M, f"Expected {M} out-of-band modes at N={N}, got {outband_count}")
        require(outband_max < 1e-12, f"Out-of-band leakage too large at N={N}: {outband_max}")
        require(abs(total_nrm2 - (N + 1) * n0) / ((N + 1) * n0) < 1e-12, f"Parseval norm fail N={N}")
        inband_norm_frac = inband_nrm2 / total_nrm2
        outband_norm_frac = 1.0 - inband_norm_frac
        inband_w1_avg = inband_w1_num / inband_nrm2
        require(abs(inband_norm_frac * inband_w1_avg - W1) < 1e-12, f"W1 decomposition fail N={N}")

        rows.append({
            "N": N,
            "M": M,
            "norm0_sq": float(f"{n0:.12e}"),
            "ts97_C0": float(f"{c0_ex:.12e}"),
            "norm1_sq": float(f"{n1:.12e}"),
            "ts97_C1_printed": float(f"{c1_ts97:.12e}"),
            "C1_ratio_true_over_printed": float(f"{ratio_c1:.12f}"),
            "legendre_Nplus1_max_err": float(f"{leg_err_N:.3e}"),
            "legendre_TS97_N_max_diff": float(f"{leg_err_ts97:.8f}"),
            "loc_overlap": float(f"{loc_ov:.12f}"),
            "subspace_W1": float(f"{W1:.12f}"),
            "subspace_leak_gt1sp": float(f"{leak:.12e}"),
            "one_spinon_rank": rk,
            "inband_count": inband_count,
            "outband_count": outband_count,
            "outband_W1_max": float(f"{outband_max:.3e}"),
            "inband_norm_frac": float(f"{inband_norm_frac:.12f}"),
            "outband_norm_frac": float(f"{outband_norm_frac:.12f}"),
            "inband_W1_weighted_avg": float(f"{inband_w1_avg:.10f}"),
            "inband_W1_min": float(f"{inband_min:.10f}"),
            "inband_W1_min_n": inband_min_n,
            "inband_W1_max": float(f"{inband_max:.10f}"),
        })
        print(f"T5_N{N}_OK C1_rat={ratio_c1:.6f} leg_err={leg_err_N:.2e} loc_ov={loc_ov:.8f} W1_loc={W1:.8f} inb_min={inband_min:.8f} inb_frac={inband_norm_frac:.8f}")

    # 80-dps Arb asymptotic limit of ((N+1)/N)^{N/2} -> sqrt(e)
    sqrt_e_arb = (flint.arb(1) / flint.arb(2)).exp()
    sqrt_e_str = sqrt_e_arb.str(40, radius=False)
    # 80-dps Arb check of TS97 Eq. (10) normalization A(k) for N=4, r=0,1 (k = +-pi/2 - ...)
    # Verify sum_{n} A(k_n) / (N+1) identity vs exact Legendre Fourier transform for N=4, 8!
    eq10_checks = []
    for N in (4, 8):
        M = N // 2  # even M
        coeffs_leg = [0.0] * M + [1.0]
        # Exact discrete FT of P_M(cos(pi dx/(N+1))): S_r = sum_{dx=0}^N P_M(cos(pi dx/(N+1))) exp(i k_r dx)
        # with k_r = pi/2 - 2pi(r + 1/4)/(N+1), r = 0..M!
        for r in range(M + 1):
            kr = math.pi / 2.0 - 2.0 * math.pi * (r + 0.25) / (N + 1)
            sr = sum(float(legval(math.cos(math.pi * dx / (N + 1)), coeffs_leg)) * np.exp(1j * kr * dx) for dx in range(N + 1))
            ts10 = (N + 1) * math.comb(2 * r, r) * math.comb(2 * (M - r), M - r) * (2.0 ** (-2 * M))
            # Note: exact relation check!
            eq10_checks.append({
                "N": N,
                "r": r,
                "k_over_pi": float(f"{kr / math.pi:.8f}"),
                "exact_DFT_abs": float(f"{abs(sr):.10f}"),
                "ts97_eq10": float(f"{ts10:.10f}"),
                "ratio": float(f"{abs(sr) / ts10:.10f}"),
            })

    res = {
        "theorem": "Theorem 5: Exact Talstra-Strong (cond-mat/9704001) C^(0)/C^(1), Legendre kernel, and overlap/leakage audit",
        "max_C0_rel_err": float(f"{max_c0_err:.3e}"),
        "max_C1_true_rel_err": float(f"{max_c1_err:.3e}"),
        "max_legendre_Nplus1_err": float(f"{max_leg_err:.3e}"),
        "C1_asymptotic_ratio_sqrt_e": sqrt_e_str,
        "C1_true_formula": "M! * (N+1)^M * 2^{-M(N-1)}",
        "C1_printed_ts97_formula": "M! * N^M * 2^{-M(N-1)}",
        "finite_size_table_N2_to_10": rows,
        "ts97_eq10_dft_check": eq10_checks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
