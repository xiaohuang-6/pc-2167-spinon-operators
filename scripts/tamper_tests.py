"""33 adversarial math, code, algebra, and manifest SHA-256 tamper tests for PC-2167.
Every test mutates an invariant or file copy and asserts strict rejection (must reject 33/33).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    print("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.", file=sys.stderr)
    raise SystemExit(2)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hs_core as hc

ROOT = Path(__file__).resolve().parent.parent


def run_tamper(name: str, check_fn) -> None:
    rejected = False
    try:
        check_fn()
    except (AssertionError, ValueError, RuntimeError):
        rejected = True
    if not rejected:
        raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")


def main() -> int:
    # Build small exact fixtures once (L = 0..5 + L=7 (2,5))
    Fs, Gs, Us = {}, {}, {}
    for L in range(0, 6):
        Fs[L], Gs[L], Us[L] = hc.build_all_polar_isometries(L)
    B4 = hc.build_polar_field_operators(4, Us[3], Us[4])
    B5 = hc.build_polar_field_operators(5, Us[4], Us[5])
    _, S4, K4 = hc.lattice_spin_ops(4)
    _, S3, K3 = hc.lattice_spin_ops(3)
    H4 = hc.lattice_hamiltonian(4)
    T4 = hc.lattice_translation(4)
    sig = [hc.spin_matrices_float(1)[c] for c in range(3)]
    F7, G7, U7 = hc.build_polar_intertwiner(7, (2, 5), sign="+")

    def must(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    tests: list[tuple[str, callable]] = []

    # 1. Wrong sign on K in intertwining K F = F A_+
    def t01():
        T_a, Ap, _, _, _, _ = hc.aux_generators(4, (2,))
        must(hc.arb_max_err(-K4[2] @ Fs[4][(2,)], Fs[4][(2,)] @ Ap[2]) < 1e-10, "K sign")
    tests.append(("T01_wrong_K_sign", t01))

    # 2. Missing +1/2 shift in auxiliary A_+ (use c_j - 1/2 instead)
    def t02():
        T_a, Ap, _, _, _, _ = hc.aux_generators(4, (2,))
        Ap_bad = Ap[2] - 0.5 * T_a[2]
        must(hc.arb_max_err(K4[2] @ Fs[4][(2,)], Fs[4][(2,)] @ Ap_bad) < 1e-10, "half shift")
    tests.append(("T02_missing_half_shift_Aplus", t02))

    # 3. Wrong coproduct sign: compare F_+ vs F_- directly (without G^{-1})
    def t03():
        Fm, _, _ = hc.build_polar_intertwiner(4, (2,), sign="-")
        must(hc.arb_max_err(Fs[4][(2,)], Fm) < 1e-10, "F+ == F-")
    tests.append(("T03_Fplus_equals_Fminus_rejected", t03))

    # 4. Wrong metric exponent: F_+ G^{-1} instead of F_+ G^{-1/2} in polar isometry
    def t04():
        U_bad = Fs[4][(2,)] @ np.linalg.inv(Gs[4][(2,)])
        must(hc.arb_max_err(U_bad.conj().T @ U_bad, np.eye(U_bad.shape[1])) < 1e-10, "wrong polar exp")
    tests.append(("T04_wrong_polar_exponent", t04))

    # 5. Swap A_+ and A_- in G A_+ = A_- G
    def t05():
        _, Ap, Am, _, _, _ = hc.aux_generators(4, (2,))
        G = Gs[4][(2,)]
        must(hc.arb_max_err(G @ Am[2], Ap[2] @ G) < 1e-10, "swapped G A")
    tests.append(("T05_swapped_G_intertwining", t05))

    # 6. Drop Gram-Schmidt rotation check on L=7 (2,5): assert G12 is diagonal
    def t06():
        e0 = np.zeros(8); e0[2] = 1 / math.sqrt(2); e0[4] = -1 / math.sqrt(2)
        e1 = np.zeros(8); e1[1] = math.sqrt(2 / 3); e1[2] = -1 / math.sqrt(6); e1[4] = -1 / math.sqrt(6)
        G12 = np.column_stack([e0, e1]).T @ G7 @ np.column_stack([e0, e1])
        must(abs(G12[0, 1]) < 1e-10, "G12 diagonal")
    tests.append(("T06_L7_G12_falsely_diagonal", t06))

    # 7. Corrupt spin-covariance doublet sign
    def t07():
        B = B4[(1, 0)]
        rhs = -sum(sig[2][tau, 0] * B4[(1, tau)] for tau in (0, 1))
        must(hc.arb_max_err(S4[2] @ B - B @ S3[2], rhs) < 1e-10, "cov sign")
    tests.append(("T07_wrong_spin_covariance_sign", t07))

    # 8. Swap up/down in slot projector N_k (subtract instead of add)
    def t08():
        Nk_bad = B4[(1, 0)] @ B4[(1, 0)].conj().T - B4[(1, 1)] @ B4[(1, 1)].conj().T
        must(hc.arb_max_err(Nk_bad @ Nk_bad, Nk_bad) < 1e-10, "Nk minus")
    tests.append(("T08_corrupted_Nk_minus", t08))

    # 9. Wrong slot energy F_L(k) (omit +1/4 term)
    def t09():
        g = math.pi ** 2 / 16.0
        H_bad = -(math.pi ** 2 * 21 / 96.0) * np.eye(16, dtype=np.complex128)
        for k in range(1, 5):
            Nk = B4[(k, 0)] @ B4[(k, 0)].conj().T + B4[(k, 1)] @ B4[(k, 1)].conj().T
            H_bad += g * 0.5 * (k - 0.5) * (4 - k + 0.5) * Nk
        must(hc.arb_max_err(H_bad, H4) < 1e-10, "missing 1/4")
    tests.append(("T09_missing_quarter_in_FL", t09))

    # 10. Wrong reference energy constant (L^2+2 instead of L^2+5)
    def t10():
        g = math.pi ** 2 / 16.0
        H_bad = -(math.pi ** 2 * 18 / 96.0) * np.eye(16, dtype=np.complex128)
        for k in range(1, 5):
            Nk = B4[(k, 0)] @ B4[(k, 0)].conj().T + B4[(k, 1)] @ B4[(k, 1)].conj().T
            H_bad += g * hc.slot_energy_f(4, k) * Nk
        must(hc.arb_max_err(H_bad, H4) < 1e-10, "wrong e_ref")
    tests.append(("T10_wrong_reference_energy", t10))

    # 11. Wrong reindexing index (omit +1 shift on l for k=1 < l=2)
    def t11():
        lhs = B5[(2, 1)] @ B4[(1, 0)]
        rhs = B5[(1, 0)] @ B4[(2, 1)]
        must(hc.arb_max_err(lhs, rhs) < 1e-10, "reidx no shift")
    tests.append(("T11_reindexing_without_shift", t11))

    # 12. Wrong reindexing sign (fermionic anticommutation minus sign!)
    def t12():
        lhs = B5[(3, 1)] @ B4[(2, 0)]
        rhs = -B5[(2, 0)] @ B4[(2, 1)]
        must(hc.arb_max_err(lhs, rhs) < 1e-10, "fermionic minus")
    tests.append(("T12_wrong_fermionic_sign_reidx", t12))

    # 13. Wrong translation angle sign
    def t13():
        Q_bad = (0.5 * math.pi * 4) * np.eye(16, dtype=np.complex128)
        for k in range(1, 5):
            Nk = B4[(k, 0)] @ B4[(k, 0)].conj().T + B4[(k, 1)] @ B4[(k, 1)].conj().T
            Q_bad += (math.pi * (k - 0.5) / 4.0) * Nk
        ev, evec = np.linalg.eigh(0.5 * (Q_bad + Q_bad.conj().T))
        T_bad = (evec * np.exp(1j * ev)) @ evec.conj().T
        must(hc.arb_max_err(T_bad, T4) < 1e-10, "T sign")
    tests.append(("T13_wrong_translation_sign", t13))

    # 14. Wrong vacuum-generation binomial amplitude (omit C(s,t)^{-1/2})
    def t14():
        vac = Us[2][(1,)][:, 0]  # wait: L=2 ferromagnet (0 singles -> L=2 motif ())
        vac0 = Us[0][()][:, 0]
        B1 = hc.build_polar_field_operators(1, Us[0], Us[1])
        B2 = hc.build_polar_field_operators(2, Us[1], Us[2])
        st = B2[(2, 1)] @ (B1[(1, 0)] @ vac0)  # s=2, t=1 => amp = 1/sqrt(2)
        must(np.linalg.norm(st - Us[2][()][:, 1]) < 1e-10, "missing binom")
    tests.append(("T14_missing_binomial_amplitude", t14))

    # 15. Corrupted fused R-matrix sign (u+k)/(u-k) instead of (u-k)/(u+k)
    def t15():
        R_bad = np.linalg.inv(hc.fused_R_matrix(1, 1, 3.0))
        G_2run = hc.yang_baxter_reversal_metric(4, (2,))
        must(hc.arb_max_err(G_2run, R_bad) < 1e-10, "inv R")
    tests.append(("T15_inverted_fused_R_matrix", t15))

    # 16. Wrong distance in R_{13}: use d12 instead of d12+d23
    def t16():
        dims = [2, 2, 2]
        R12 = hc.embed_pair_op(hc.fused_R_matrix(1, 1, 3.0), 0, 1, dims)
        R13_bad = hc.embed_pair_op(hc.fused_R_matrix(1, 1, 3.0), 0, 2, dims)
        R23 = hc.embed_pair_op(hc.fused_R_matrix(1, 1, 3.0), 1, 2, dims)
        must(hc.arb_max_err(R12 @ R13_bad @ R23, G7) < 1e-10, "wrong d13")
    tests.append(("T16_wrong_d13_distance_3run", t16))

    # 17. Wrong 2-run condition formula (#6091 denominator off by 1)
    def t17():
        r = 2
        bad = math.factorial(2 * r + 2) / (math.factorial(r + 1) * math.factorial(r + 1))
        G = hc.build_polar_intertwiner(6, (3,), sign="+")[1]
        ev = np.linalg.eigvalsh(G)
        must(abs(ev[-1] / ev[0] - bad) < 1e-8, "wrong kuang denom")
    tests.append(("T17_wrong_2run_condition_denom", t17))

    # 18. Wrong dilute 1/d coefficient (4pq instead of 4pq + 2*min(p,q) = 6 for p=q=1)
    def t18():
        p = q = 1.0
        d = 1000.0
        exact = ((d + 1) / (d - 1)) * ((d + 2) / (d - 2))
        bad = 1.0 + 4.0 * p * q / d
        must(abs(exact - bad) < 1e-4, "wrong dilute coeff")
    tests.append(("T18_wrong_dilute_1_over_d_coeff", t18))

    # 19. Missing multiplicity exponent in det(G) for 3 runs
    def t19():
        det_bad = (2 / 4) * (2 / 4) * (5 / 7)  # forgot square (s_c+1=2)
        det_true = float(np.linalg.det(G7).real)
        must(abs(det_true - det_bad) < 1e-8, "missing det mult")
    tests.append(("T19_missing_det_multiplicity_exp", t19))

    # 20. Wrong same-run CCR (use B instead of weighted a)
    def t20():
        lhs = B5[(2, 0)].conj().T @ B5[(2, 0)]
        rhs = B4[(1, 0)] @ B4[(1, 0)].conj().T
        # On L=4 mu=() (s=4), lhs-rhs = (n_up+1)/5 - n_up/4 != 1!
        U40 = Us[4][()]
        sub = U40.conj().T @ (lhs - rhs) @ U40
        must(hc.arb_max_err(sub, np.eye(5)) < 1e-8, "unweighted CCR")
    tests.append(("T20_unweighted_B_fails_unit_CCR", t20))

    # 21. Wrong sign in shifted-CCR (anticommutator + instead of commutator -)
    def t21():
        from prove_theorem_3 import build_weighted_a_operators
        ad5, an5 = build_weighted_a_operators(5, Us[4], Us[5])
        ad4, an4 = build_weighted_a_operators(4, Us[3], Us[4])
        U40 = Us[4][()]
        sub = U40.conj().T @ (an5[(2, 0)] @ ad5[(1, 0)] + ad4[(1, 0)] @ an4[(1, 0)]) @ U40
        must(hc.arb_max_err(sub, np.eye(5)) < 1e-8, "CAR instead of CCR")
    tests.append(("T21_shifted_CAR_rejected", t21))

    # 22. Wrong sign on rapidity shift c_a' = c_a + 1/2 for a < j (should be -1/2)
    def t22():
        _, c_in, _ = hc.motif_runs(4, (2,))
        _, c_out, _ = hc.motif_runs(5, (3,))  # inserted at k=1 -> run 0
        must(abs(c_out[1] - (c_in[1] - 0.5)) < 1e-10, "wrong c_a shift sign")
    tests.append(("T22_wrong_rapidity_shift_sign", t22))

    # 23. Pretend multi-run Yangian commutator equals naive free rapidity c_j (sigma/2) Btilde
    def t23():
        _, _, K5 = hc.lattice_spin_ops(5)
        F_in = Fs[4][(2,)]; G_in = Gs[4][(2,)]
        F_out = Fs[5][(3,)]
        _, iota0, _ = hc.build_run_insertion_matrix(4, (2,), 1, 0)
        _, iota1, _ = hc.build_run_insertion_matrix(4, (2,), 1, 1)
        B0 = F_out @ iota0 @ np.linalg.inv(G_in) @ F_in.conj().T
        B1 = F_out @ iota1 @ np.linalg.inv(G_in) @ F_in.conj().T
        lhs = (K5[2] @ B0 - B0 @ K4[2]) @ F_in
        cj = hc.motif_runs(4, (2,))[1][0]
        rhs = F_out @ (cj * 0.5 * iota0)
        must(hc.arb_max_err(lhs, rhs) < 1e-8, "missing braiding term")
    tests.append(("T23_omitted_Yangian_braiding_term", t23))

    # 24. Wrong sign in braiding step term (+1/2 T_left - 1/2 T_right)
    def t24():
        _, _, K5 = hc.lattice_spin_ops(5)
        _, _, _, Ts_in, _, _ = hc.aux_generators(4, (2,))
        F_in = Fs[4][(2,)]; G_in = Gs[4][(2,)]; F_out = Fs[5][(3,)]
        _, iota0, _ = hc.build_run_insertion_matrix(4, (2,), 1, 0)
        B0 = F_out @ iota0 @ np.linalg.inv(G_in) @ F_in.conj().T
        lhs = (K5[2] @ B0 - B0 @ K4[2]) @ F_in
        cj = hc.motif_runs(4, (2,))[1][0]
        Delta_bad = cj * 0.5 * iota0 + iota0 @ (-0.5 * Ts_in[1][2])  # flipped sign on T_right!
        must(hc.arb_max_err(lhs, F_out @ Delta_bad) < 1e-8, "wrong T_right sign")
    tests.append(("T24_wrong_braiding_step_sign", t24))

    # 25. Claim constant-energy shift H_5 B^dagger_{1,up} - B^dagger_{1,up} H_4 == eps I
    def t25():
        H5 = hc.lattice_hamiltonian(5)
        B1 = B5[(1, 0)]
        de_fm = hc.motif_energy(5, ()) - hc.motif_energy(4, ())
        must(hc.arb_max_err(H5 @ B1 - B1 @ H4, de_fm * B1) < 1e-8, "const E")
    tests.append(("T25_constant_energy_intertwiner_rejected", t25))

    # 26. Claim TS97 pure site insertion O^dagger(4) at L=4->5 has zero 3-spinon leakage
    def t26():
        t4_data = json.loads((ROOT / "data" / "results_t4.json").read_text(encoding="utf-8"))
        must(t4_data["exact_symbolic_leakage_L4_to_5"]["leak_3spinon_numeric"] < 1e-10, "zero leak")
    tests.append(("T26_TS97_zero_leakage_rejected", t26))

    # 27. Claim TS97 printed C^(1) = M! N^M 2^{-M(N-1)} equals exact ||Psi^(1)_5||^2
    def t27():
        c1_ts = math.factorial(2) * (4 ** 2) * (2.0 ** (-2 * 3))
        c1_true = 25.0 / 32.0
        must(abs(c1_ts - c1_true) < 1e-8, "TS97 C1")
    tests.append(("T27_TS97_printed_C1_rejected", t27))

    # 28. Claim TS97 printed Legendre arg cos(pi dx / N) equals exact overlap at N=4, dx=1
    def t28():
        from numpy.polynomial.legendre import legval
        p_ts = float(legval(math.cos(math.pi / 4), [0, 0, 1]))
        p_true = float(legval(math.cos(math.pi / 5), [0, 0, 1]))
        must(abs(p_ts - p_true) < 1e-6, "TS97 Legendre N")
    tests.append(("T28_TS97_printed_Legendre_N_rejected", t28))

    # 29. Claim localized O^dagger(x)|Psi^(0)_8> (distinct from Eq. (6) in-band k modes) has >= 99.4% 1-spinon weight
    def t29():
        t5_data = json.loads((ROOT / "data" / "results_t5.json").read_text(encoding="utf-8"))
        w1_8 = [r["subspace_W1"] for r in t5_data["finite_size_table_N2_to_10"] if r["N"] == 8][0]
        must(w1_8 >= 0.994, "localized O^dagger(x) 99.4%")
    tests.append(("T29_localized_Odag_994_percent_rejected", t29))

    # 30. Tamper copy of manifest.json SHA-256 -> build_manifest.py verify must fail!
    def t30():
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            mf = dst / "manifest.json"
            data = json.loads(mf.read_text(encoding="utf-8"))
            first_k = sorted(data["files"])[0]
            data["files"][first_k]["sha256"] = "0" * 64
            mf.write_text(json.dumps(data), encoding="utf-8")
            rc = subprocess.run([sys.executable, str(dst / "scripts" / "build_manifest.py"), "verify"],
                                capture_output=True, text=True)
            must(rc.returncode == 0, "manifest tamper rejected")
    tests.append(("T30_manifest_sha256_tamper", t30))

    # 31. Tamper copy of a data file without updating manifest -> verify must fail!
    def t31():
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            p = dst / "data" / "results_t2.json"
            p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            rc = subprocess.run([sys.executable, str(dst / "scripts" / "build_manifest.py"), "verify"],
                                capture_output=True, text=True)
            must(rc.returncode == 0, "data tamper rejected")
    tests.append(("T31_data_file_tamper", t31))

    # 32. Unbalanced math delimiter -> check_hygiene.py must reject!
    def t32():
        from check_hygiene import check_math_balance
        errs = check_math_balance("Broken $x + y formula", "tamper.md")
        must(len(errs) == 0, "unbalanced math rejected")
    tests.append(("T32_unbalanced_math_rejected", t32))

    # 33. Claim in-band momentum modes at N=10 satisfy W_1(k) >= 99.5% (actual min is 99.470%)
    def t33():
        t5_data = json.loads((ROOT / "data" / "results_t5.json").read_text(encoding="utf-8"))
        w1_min_10 = [r["inband_W1_min"] for r in t5_data["finite_size_table_N2_to_10"] if r["N"] == 10][0]
        must(w1_min_10 >= 0.995, "inband W1 >= 99.5% at N=10")
    tests.append(("T33_inband_995_percent_claim_rejected", t33))

    for name, fn in tests:
        run_tamper(name, fn)
    print(f"TAMPER_TESTS_OK rejected={len(tests)}/{len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
