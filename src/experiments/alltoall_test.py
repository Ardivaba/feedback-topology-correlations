#!/usr/bin/env python3
"""
ALL-TO-ALL FEEDBACK TEST
=========================
Tests the cos^2(theta) bound prediction on hardware.

ALL-TO-ALL feedback: each qubit is flipped by every OTHER qubit's measurement.
No self-loops. For N=3: 6 conditional X gates per round.

CIRCUITS (all 3-qubit):
  FLAT:       No feedback (baseline).
  ALL_TO_ALL: Each qubit flipped by every other qubit.

ANGLES: 30, 45, 60, 90, 120 degrees.

THEORY PREDICTIONS (from Markov chain):
  Spatial correlation = alpha*beta*(p-q)^2 / [mu*(1-mu)]
  where alpha is computed from the parity-balanced partition.
  Bound: cos^2(theta), achieved when alpha = 1/2.

USAGE:
  python alltoall_test.py
"""

import numpy as np
from itertools import product
import json, sys
import os
from datetime import datetime

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOTS = True
except ImportError:
    HAS_PLOTS = False

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# =============================================================
# CONFIG
# =============================================================
IBM_TOKEN = os.environ["QISKIT_IBM_TOKEN"]
ROUNDS = 8
SHOTS = 8192
IDLE = 20
SKIP = {"ibm_marrakesh"}
MAX_BACKENDS = 1

THETAS_DEG = [30, 45, 60, 90, 120]
CIRCUIT_NAMES = ["FLAT", "ALL_TO_ALL"]
N_QUBITS = 3


# =============================================================
# MARKOV CHAIN THEORY (CPU)
# =============================================================

OUTCOMES_3 = list(product([0, 1], repeat=3))


def p1(theta, q):
    return np.sin(theta / 2) ** 2 if q == 0 else np.cos(theta / 2) ** 2


def feedback_flat_3(mA, mB, mC):
    return (mA, mB, mC)


def feedback_alltoall_3(mA, mB, mC):
    """ALL-TO-ALL: each qubit flipped by every OTHER qubit.
    qubit A flipped by B and C: qA = mA XOR mB XOR mC
    qubit B flipped by A and C: qB = mB XOR mA XOR mC
    qubit C flipped by A and B: qC = mC XOR mA XOR mB"""
    qA = mA ^ mB ^ mC
    qB = mB ^ mA ^ mC
    qC = mC ^ mA ^ mB
    return (qA, qB, qC)


FEEDBACK_FNS = {
    "FLAT": feedback_flat_3,
    "ALL_TO_ALL": feedback_alltoall_3,
}


def build_transition_matrix_3(fb_fn, theta):
    T = np.zeros((8, 8))
    for i, (mA, mB, mC) in enumerate(OUTCOMES_3):
        qA, qB, qC = fb_fn(mA, mB, mC)
        for j, (nA, nB, nC) in enumerate(OUTCOMES_3):
            pA = p1(theta, qA) if nA == 1 else 1 - p1(theta, qA)
            pB = p1(theta, qB) if nB == 1 else 1 - p1(theta, qB)
            pC = p1(theta, qC) if nC == 1 else 1 - p1(theta, qC)
            T[i, j] = pA * pB * pC
    return T


def stationary_distribution(T):
    evals, evecs = np.linalg.eig(T.T)
    idx = np.argmin(np.abs(evals - 1.0))
    pi = np.real(evecs[:, idx])
    pi = np.abs(pi)
    pi = pi / pi.sum()
    return pi


def compute_correlations_3(T, pi):
    A = np.array([o[0] for o in OUTCOMES_3], dtype=float)
    B = np.array([o[1] for o in OUTCOMES_3], dtype=float)
    C = np.array([o[2] for o in OUTCOMES_3], dtype=float)
    qubits = {"A": A, "B": B, "C": C}

    means = {k: float(pi @ v) for k, v in qubits.items()}
    variances = {k: float(pi @ (v ** 2) - means[k] ** 2)
                 for k, v in qubits.items()}

    M = np.diag(pi) @ T

    results = {}
    results["means"] = {k: float(v) for k, v in means.items()}
    results["variances"] = {k: float(v) for k, v in variances.items()}

    # Same-round spatial correlations
    for k1, k2 in [("A", "B"), ("B", "C"), ("A", "C")]:
        v1, v2 = qubits[k1], qubits[k2]
        cov = float(pi @ (v1 * v2)) - means[k1] * means[k2]
        denom = np.sqrt(variances[k1] * variances[k2])
        r = float(cov / denom) if denom > 1e-12 else 0.0
        results[f"r_{k1}{k2}_spatial"] = r

    # Temporal autocorrelations
    for k in ["A", "B", "C"]:
        v = qubits[k]
        e_lag = sum(M[i, j] * v[i] * v[j]
                    for i in range(8) for j in range(8))
        cov = e_lag - means[k] ** 2
        r = float(cov / variances[k]) if variances[k] > 1e-12 else 0.0
        results[f"r_{k}{k}_temporal"] = r

    # Exchangeability
    exch = (abs(means["A"] - means["B"]) < 1e-10 and
            abs(means["B"] - means["C"]) < 1e-10 and
            abs(variances["A"] - variances["B"]) < 1e-10 and
            abs(variances["B"] - variances["C"]) < 1e-10)
    results["exchangeable"] = exch

    return results


def run_theory(thetas_deg):
    print(f"\n{'=' * 65}")
    print(f"  PART 1: MARKOV CHAIN THEORY (CPU)")
    print(f"{'=' * 65}")

    # Post-feedback state map
    for fb_name, fb_fn in FEEDBACK_FNS.items():
        states = set()
        for mA, mB, mC in OUTCOMES_3:
            qA, qB, qC = fb_fn(mA, mB, mC)
            states.add((qA, qB, qC))
        print(f"\n  {fb_name} post-feedback states:")
        for s in sorted(states):
            print(f"    |{s[0]}{s[1]}{s[2]}>")
        print(f"    N_reachable: {len(states)}")

    all_theory = {}
    for td in thetas_deg:
        theta = np.radians(td)
        cos2 = np.cos(theta) ** 2
        print(f"\n  theta = {td} deg, cos^2(theta) = {cos2:.6f}:")
        print(f"  {'Topo':<14} {'r_AA':>7} {'r_BB':>7} {'r_CC':>7} "
              f"{'AB_sp':>7} {'BC_sp':>7} {'AC_sp':>7} {'exch':>5}")
        print(f"  {'-' * 62}")

        angle_results = {}
        for fb_name, fb_fn in FEEDBACK_FNS.items():
            T = build_transition_matrix_3(fb_fn, theta)
            pi = stationary_distribution(T)
            corr = compute_correlations_3(T, pi)
            angle_results[fb_name] = corr

            ex = "yes" if corr["exchangeable"] else "no"
            print(f"  {fb_name:<14} "
                  f"{corr['r_AA_temporal']:>+7.4f} "
                  f"{corr['r_BB_temporal']:>+7.4f} "
                  f"{corr['r_CC_temporal']:>+7.4f} "
                  f"{corr['r_AB_spatial']:>+7.4f} "
                  f"{corr['r_BC_spatial']:>+7.4f} "
                  f"{corr['r_AC_spatial']:>+7.4f} "
                  f"{ex:>5}")

        # Mean spatial for ALL_TO_ALL
        ata = angle_results.get("ALL_TO_ALL", {})
        if ata:
            mean_sp = (abs(ata.get("r_AB_spatial", 0)) +
                       abs(ata.get("r_BC_spatial", 0)) +
                       abs(ata.get("r_AC_spatial", 0))) / 3
            print(f"\n  ALL_TO_ALL mean |spatial| = {mean_sp:.6f}, "
                  f"cos^2(theta) = {cos2:.6f}, "
                  f"ratio = {mean_sp / cos2:.6f}" if cos2 > 1e-10
                  else f"\n  ALL_TO_ALL mean |spatial| = {mean_sp:.6f}, "
                       f"cos^2(theta) = {cos2:.6f}")

        all_theory[td] = angle_results

    return all_theory


# =============================================================
# QUANTUM CIRCUITS
# =============================================================

def build_flat(theta, rounds, idle):
    qr = QuantumRegister(3, "q")
    cr = ClassicalRegister(3 * rounds, "meas")
    qc = QuantumCircuit(qr, cr, name="FLAT")
    for i in range(rounds):
        for q in range(3):
            qc.ry(theta, q)
        for _ in range(idle):
            for q in range(3):
                qc.id(q)
        for q in range(3):
            qc.measure(q, 3 * i + q)
    return qc


def build_alltoall(theta, rounds, idle):
    """ALL-TO-ALL: each qubit flipped by every OTHER qubit.
    After measuring A(cr+0), B(cr+1), C(cr+2):
      if B=1: flip A.  if C=1: flip A.  (A controlled by B,C)
      if A=1: flip B.  if C=1: flip B.  (B controlled by A,C)
      if A=1: flip C.  if B=1: flip C.  (C controlled by A,B)
    = 6 conditional X gates per round."""
    qr = QuantumRegister(3, "q")
    cr = ClassicalRegister(3 * rounds, "meas")
    qc = QuantumCircuit(qr, cr, name="ALL_TO_ALL")
    for i in range(rounds):
        for q in range(3):
            qc.ry(theta, q)
        for _ in range(idle):
            for q in range(3):
                qc.id(q)
        for q in range(3):
            qc.measure(q, 3 * i + q)
        if i < rounds - 1:
            # B -> A
            with qc.if_test((cr[3 * i + 1], 1)):
                qc.x(0)
            # C -> A
            with qc.if_test((cr[3 * i + 2], 1)):
                qc.x(0)
            # A -> B
            with qc.if_test((cr[3 * i + 0], 1)):
                qc.x(1)
            # C -> B
            with qc.if_test((cr[3 * i + 2], 1)):
                qc.x(1)
            # A -> C
            with qc.if_test((cr[3 * i + 0], 1)):
                qc.x(2)
            # B -> C
            with qc.if_test((cr[3 * i + 1], 1)):
                qc.x(2)
    return qc


BUILDERS = {"FLAT": build_flat, "ALL_TO_ALL": build_alltoall}


# =============================================================
# DATA EXTRACTION
# =============================================================

def extract_qubit_3(counts, rounds, qubit):
    results = []
    for bitstring, count in counts.items():
        padded = bitstring.zfill(3 * rounds)
        full = list(reversed(padded))
        bits = [int(full[3 * i + qubit]) for i in range(rounds)]
        for _ in range(count):
            results.append(bits)
    return np.array(results, dtype=float)


# =============================================================
# HARDWARE ANALYSIS
# =============================================================

def lag1_autocorr(data):
    acs = []
    for i in range(data.shape[1] - 1):
        c = np.corrcoef(data[:, i], data[:, i + 1])[0, 1]
        acs.append(float(c) if not np.isnan(c) else 0.0)
    return float(np.mean(acs))


def cross_corr(d1, d2, lag=0):
    vals = []
    for i in range(d1.shape[1] - abs(lag)):
        i1 = i if lag >= 0 else i - lag
        i2 = i + lag if lag >= 0 else i
        if i1 < d1.shape[1] and i2 < d2.shape[1]:
            c = np.corrcoef(d1[:, i1], d2[:, i2])[0, 1]
            vals.append(float(c) if not np.isnan(c) else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def analyze_hardware(all_counts, rounds, theta_deg, backend_name, theory):
    print(f"\n  {'=' * 62}")
    print(f"  {backend_name}, theta={theta_deg} deg")
    print(f"  {'=' * 62}")

    cos2 = np.cos(np.radians(theta_deg)) ** 2

    hw_results = {}
    for cname in CIRCUIT_NAMES:
        counts = all_counts[cname]
        dA = extract_qubit_3(counts, rounds, 0)
        dB = extract_qubit_3(counts, rounds, 1)
        dC = extract_qubit_3(counts, rounds, 2)

        r_AA = lag1_autocorr(dA)
        r_BB = lag1_autocorr(dB)
        r_CC = lag1_autocorr(dC)
        r_AB_sp = cross_corr(dA, dB, lag=0)
        r_BC_sp = cross_corr(dB, dC, lag=0)
        r_AC_sp = cross_corr(dA, dC, lag=0)

        mean_temp = (abs(r_AA) + abs(r_BB) + abs(r_CC)) / 3
        mean_spat = (abs(r_AB_sp) + abs(r_BC_sp) + abs(r_AC_sp)) / 3

        hw_results[cname] = {
            "r_AA_temporal": r_AA, "r_BB_temporal": r_BB,
            "r_CC_temporal": r_CC,
            "r_AB_spatial": r_AB_sp, "r_BC_spatial": r_BC_sp,
            "r_AC_spatial": r_AC_sp,
            "mean_temporal": mean_temp,
            "mean_spatial": mean_spat,
            "unif_ABC": max(abs(r_AA - r_BB), abs(r_BB - r_CC),
                           abs(r_AA - r_CC)),
            "bias_A": float(dA.mean()),
            "bias_B": float(dB.mean()),
            "bias_C": float(dC.mean()),
        }

    # Print
    print(f"\n  Hardware:")
    print(f"  {'Topo':<14} {'r_AA':>7} {'r_BB':>7} {'r_CC':>7} "
          f"{'AB_sp':>7} {'BC_sp':>7} {'AC_sp':>7}")
    print(f"  {'-' * 58}")
    for cname in CIRCUIT_NAMES:
        h = hw_results[cname]
        print(f"  {cname:<14} "
              f"{h['r_AA_temporal']:>+7.4f} "
              f"{h['r_BB_temporal']:>+7.4f} "
              f"{h['r_CC_temporal']:>+7.4f} "
              f"{h['r_AB_spatial']:>+7.4f} "
              f"{h['r_BC_spatial']:>+7.4f} "
              f"{h['r_AC_spatial']:>+7.4f}")

    # ALL_TO_ALL summary
    ata = hw_results.get("ALL_TO_ALL", {})
    if ata:
        print(f"\n  ALL_TO_ALL summary:")
        print(f"    mean |temporal| = {ata['mean_temporal']:.5f}")
        print(f"    mean |spatial|  = {ata['mean_spatial']:.5f}")
        print(f"    cos^2(theta)    = {cos2:.5f}")
        if cos2 > 1e-10:
            print(f"    hw/theory ratio = {ata['mean_spatial'] / cos2:.5f}")
        print(f"    max |q_i - q_j| = {ata['unif_ABC']:.5f}")

    # Theory comparison
    th = theory.get(theta_deg, {})
    if th:
        print(f"\n  Theory vs Hardware delta:")
        print(f"  {'Topo':<14} {'temp_d':>8} {'spat_d':>8}")
        print(f"  {'-' * 32}")
        for cname in CIRCUIT_NAMES:
            if cname in th:
                t = th[cname]
                h = hw_results[cname]
                t_temp = (abs(t.get("r_AA_temporal", 0)) +
                          abs(t.get("r_BB_temporal", 0)) +
                          abs(t.get("r_CC_temporal", 0))) / 3
                t_spat = (abs(t.get("r_AB_spatial", 0)) +
                          abs(t.get("r_BC_spatial", 0)) +
                          abs(t.get("r_AC_spatial", 0))) / 3
                print(f"  {cname:<14} "
                      f"{h['mean_temporal'] - t_temp:>+8.5f} "
                      f"{h['mean_spatial'] - t_spat:>+8.5f}")

    return hw_results


# =============================================================
# PLOTTING
# =============================================================

def plot_results(all_hw, theory, filename="alltoall_results.png"):
    if not HAS_PLOTS or not all_hw:
        return

    backend = list(all_hw.keys())[0]
    bdata = all_hw[backend]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"ALL-TO-ALL Feedback Test (N=3, {backend})",
                 fontsize=14, fontweight="bold")

    # Panel 1: Spatial correlation vs theta (theory + hardware)
    ax = axes[0, 0]
    thetas_fine = np.linspace(5, 175, 200)
    cos2_curve = np.cos(np.radians(thetas_fine)) ** 2
    ax.plot(thetas_fine, cos2_curve, "k--", lw=1.5,
            label="cos$^2$($\\theta$) bound")

    # Theory points
    theory_spats = []
    for td in THETAS_DEG:
        th = theory.get(td, {}).get("ALL_TO_ALL", {})
        if th:
            sp = (abs(th.get("r_AB_spatial", 0)) +
                  abs(th.get("r_BC_spatial", 0)) +
                  abs(th.get("r_AC_spatial", 0))) / 3
            theory_spats.append((td, sp))
    if theory_spats:
        ts, ss = zip(*theory_spats)
        ax.plot(ts, ss, "bs", ms=8, label="theory (Markov)")

    # Hardware points
    hw_spats = []
    for td in THETAS_DEG:
        if td in bdata and "ALL_TO_ALL" in bdata[td]:
            sp = bdata[td]["ALL_TO_ALL"]["mean_spatial"]
            hw_spats.append((td, sp))
    if hw_spats:
        ts, ss = zip(*hw_spats)
        ax.plot(ts, ss, "ro", ms=8, label="hardware")

    ax.set_xlabel("$\\theta$ (degrees)")
    ax.set_ylabel("Mean |spatial correlation|")
    ax.set_title("Spatial correlation vs $\\theta$")
    ax.legend()
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)

    # Panel 2: Temporal correlation vs theta
    ax = axes[0, 1]

    # FLAT temporal (theory = 0.5 at all theta != 90)
    flat_temps = []
    ata_temps = []
    for td in THETAS_DEG:
        if td in bdata:
            if "FLAT" in bdata[td]:
                flat_temps.append((td, bdata[td]["FLAT"]["mean_temporal"]))
            if "ALL_TO_ALL" in bdata[td]:
                ata_temps.append((td, bdata[td]["ALL_TO_ALL"]["mean_temporal"]))

    if flat_temps:
        ts, vs = zip(*flat_temps)
        ax.plot(ts, vs, "g^-", ms=8, label="FLAT (hw)")
    if ata_temps:
        ts, vs = zip(*ata_temps)
        ax.plot(ts, vs, "ro-", ms=8, label="ALL_TO_ALL (hw)")

    # Theory temporal for FLAT
    flat_theory_temps = []
    for td in THETAS_DEG:
        th = theory.get(td, {}).get("FLAT", {})
        if th:
            t = (abs(th.get("r_AA_temporal", 0)) +
                 abs(th.get("r_BB_temporal", 0)) +
                 abs(th.get("r_CC_temporal", 0))) / 3
            flat_theory_temps.append((td, t))
    if flat_theory_temps:
        ts, vs = zip(*flat_theory_temps)
        ax.plot(ts, vs, "g--", ms=5, lw=1, label="FLAT (theory)")

    ax.set_xlabel("$\\theta$ (degrees)")
    ax.set_ylabel("Mean |temporal autocorrelation|")
    ax.set_title("Temporal correlation vs $\\theta$")
    ax.legend()
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)

    # Panel 3: Exchangeability (max qubit difference) vs theta
    ax = axes[1, 0]
    unifs = []
    for td in THETAS_DEG:
        if td in bdata and "ALL_TO_ALL" in bdata[td]:
            unifs.append((td, bdata[td]["ALL_TO_ALL"]["unif_ABC"]))
    if unifs:
        ts, vs = zip(*unifs)
        ax.bar(ts, vs, width=8, color="coral", edgecolor="black")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("$\\theta$ (degrees)")
    ax.set_ylabel("max |r_ii - r_jj| (temporal)")
    ax.set_title("Qubit distinguishability (lower = more identical)")
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)

    # Panel 4: Per-pair spatial at each theta
    ax = axes[1, 1]
    pair_colors = {"AB": "#E53935", "BC": "#1E88E5", "AC": "#43A047"}
    for pair, color in pair_colors.items():
        vals = []
        for td in THETAS_DEG:
            if td in bdata and "ALL_TO_ALL" in bdata[td]:
                h = bdata[td]["ALL_TO_ALL"]
                vals.append((td, h[f"r_{pair}_spatial"]))
        if vals:
            ts, vs = zip(*vals)
            ax.plot(ts, vs, "o-", color=color, ms=6, label=pair)

    ax.plot(thetas_fine, cos2_curve, "k--", lw=1, alpha=0.5,
            label="cos$^2$($\\theta$)")
    ax.set_xlabel("$\\theta$ (degrees)")
    ax.set_ylabel("Spatial correlation")
    ax.set_title("Per-pair spatial correlation")
    ax.legend()
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved: {filename}")


# =============================================================
# IBM CONNECTION
# =============================================================

def connect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(
        channel="ibm_quantum_platform", token=IBM_TOKEN)


def get_backends(service, max_n, skip):
    backends = service.backends(operational=True, simulator=False)
    filtered = [b for b in backends if b.name not in skip]
    filtered = [b for b in filtered if b.status().pending_jobs < 200]
    return sorted(filtered, key=lambda b: b.status().pending_jobs)[:max_n]


# =============================================================
# MAIN
# =============================================================

def main():
    print("=" * 65)
    print("  ALL-TO-ALL FEEDBACK TEST (N=3)")
    print("  Prediction: spatial correlation = cos^2(theta)")
    print("=" * 65)
    print(f"  Circuits: {CIRCUIT_NAMES}")
    print(f"  Angles: {THETAS_DEG} degrees")
    print(f"  Rounds: {ROUNDS}, Shots: {SHOTS}, Idle: {IDLE}")

    # --- Theory ---
    theory = run_theory(THETAS_DEG)

    # --- Build circuits ---
    print(f"\n\n{'=' * 65}")
    print(f"  PART 2: HARDWARE EXPERIMENT")
    print(f"{'=' * 65}")

    all_circuits = {}
    for td in THETAS_DEG:
        theta = np.radians(td)
        for cname, builder in BUILDERS.items():
            key = f"{cname}_{td}"
            qc = builder(theta, ROUNDS, IDLE)
            all_circuits[key] = qc

    circuit_keys = list(all_circuits.keys())
    circuit_list = [all_circuits[k] for k in circuit_keys]
    print(f"\n  Built {len(circuit_list)} circuits:")
    for k, qc in zip(circuit_keys, circuit_list):
        print(f"    {k}: {qc.num_qubits}q, {qc.size()} gates")

    # --- Connect ---
    print(f"\n  Connecting to IBM Quantum...")
    service = connect()
    backends = get_backends(service, MAX_BACKENDS, SKIP)
    print(f"  Backends ({len(backends)}):")
    for b in backends:
        print(f"    - {b.name} (queue: {b.status().pending_jobs})")

    if not backends:
        print("  No backends available.")
        sys.exit(1)

    # --- Run ---
    all_hw = {}
    backend = backends[0]

    print(f"\n  Running on {backend.name}")
    try:
        from qiskit_ibm_runtime import SamplerV2

        pm = generate_preset_pass_manager(
            backend=backend, optimization_level=1)
        transpiled = pm.run(circuit_list)

        print(f"  Transpiled gate counts:")
        for k, tqc in zip(circuit_keys, transpiled):
            print(f"    {k}: {tqc.size()} gates")

        sampler = SamplerV2(backend)
        job = sampler.run(transpiled, shots=SHOTS)
        print(f"  Job ID: {job.job_id()}")
        print(f"  Waiting...")
        result = job.result()

        # Extract counts
        counts_by_key = {}
        for i, k in enumerate(circuit_keys):
            counts = result[i].data.meas.get_counts()
            counts_by_key[k] = counts

        # Analyze per angle
        backend_results = {}
        for td in THETAS_DEG:
            angle_counts = {}
            for cname in CIRCUIT_NAMES:
                key = f"{cname}_{td}"
                angle_counts[cname] = counts_by_key[key]

            hw = analyze_hardware(
                angle_counts, ROUNDS, td, backend.name, theory)
            backend_results[td] = hw

        all_hw[backend.name] = backend_results

    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # --- Summary: cos^2(theta) test ---
    print(f"\n{'#' * 65}")
    print(f"  cos^2(theta) BOUND TEST")
    print(f"{'#' * 65}")

    print(f"\n  {'theta':>6} {'cos^2':>8} {'theory':>8} {'hardware':>8} "
          f"{'hw/cos^2':>8} {'exch':>8}")
    print(f"  {'-' * 50}")

    for td in THETAS_DEG:
        cos2 = np.cos(np.radians(td)) ** 2

        # Theory
        th = theory.get(td, {}).get("ALL_TO_ALL", {})
        t_spat = 0.0
        if th:
            t_spat = (abs(th.get("r_AB_spatial", 0)) +
                      abs(th.get("r_BC_spatial", 0)) +
                      abs(th.get("r_AC_spatial", 0))) / 3

        # Hardware
        h_spat = 0.0
        h_exch = 0.0
        bdata = all_hw.get(backend.name, {}).get(td, {})
        if "ALL_TO_ALL" in bdata:
            h_spat = bdata["ALL_TO_ALL"]["mean_spatial"]
            h_exch = bdata["ALL_TO_ALL"]["unif_ABC"]

        ratio = h_spat / cos2 if cos2 > 1e-10 else float("nan")

        print(f"  {td:>6} {cos2:>8.5f} {t_spat:>8.5f} {h_spat:>8.5f} "
              f"{ratio:>8.4f} {h_exch:>8.5f}")

    # --- Plot ---
    plot_results(all_hw, theory)

    # --- Save ---
    output = {
        "experiment": "ALL-TO-ALL Feedback Test (N=3)",
        "timestamp": datetime.now().isoformat(),
        "config": {"rounds": ROUNDS, "shots": SHOTS, "idle": IDLE,
                   "thetas_deg": THETAS_DEG, "n_qubits": N_QUBITS},
        "theory": {str(k): {cn: v for cn, v in av.items()}
                   for k, av in theory.items()},
        "hardware": {backend_name: {str(td): hw
                                    for td, hw in bdata.items()}
                     for backend_name, bdata in all_hw.items()},
    }
    with open("alltoall_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n  Data: alltoall_results.json")
    print(f"\n{'=' * 65}")
    print(f"  Analysis complete. {len(THETAS_DEG)} angles, "
          f"{len(CIRCUIT_NAMES)} circuits, 1 backend.")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
