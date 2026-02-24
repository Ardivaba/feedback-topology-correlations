#!/usr/bin/env python3
"""
FEEDBACK TOPOLOGY SEARCH
=========================
Given the discovery that N=2 ring is singular (only case with sameness),
systematically explore ALL possible feedback topologies for N=2,3,4 qubits
to find which ones produce:
  1. Exchangeability (all qubits statistically identical)
  2. Spatial correlation (qubits correlated with each other)
  3. Minimal temporal correlation (qubits forget their own past)

Topologies are encoded as directed graphs: edge (i,j) means
"if qubit i measures 1, flip qubit j".

For N=3: 9 possible edges (including self-loops), 2^9 = 512 topologies.
Tractable to enumerate completely.
"""

import numpy as np
from itertools import product, combinations
from collections import Counter

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOTS = True
except ImportError:
    HAS_PLOTS = False


def apply_feedback(measurement, edges, n):
    """Apply feedback defined by edge list.
    edges: list of (source, target) pairs.
    If qubit source measured 1, flip qubit target.
    Multiple flips stack as XOR."""
    post = list(measurement)
    for src, tgt in edges:
        if measurement[src] == 1:
            post[tgt] ^= 1
    return tuple(post)


def p1(theta, q):
    return np.sin(theta / 2) ** 2 if q == 0 else np.cos(theta / 2) ** 2


def analyze_topology(edges, n, theta_deg):
    """Full Markov chain analysis for a feedback topology."""
    theta = np.radians(theta_deg)
    all_m = list(product([0, 1], repeat=n))
    n_states = len(all_m)

    # Reachable post-feedback states
    reachable = set()
    for m in all_m:
        s = apply_feedback(m, edges, n)
        reachable.add(s)

    # Build transition matrix
    T = np.zeros((n_states, n_states))
    for i, m in enumerate(all_m):
        post = apply_feedback(m, edges, n)
        for j, m_next in enumerate(all_m):
            prob = 1.0
            for k in range(n):
                pk = p1(theta, post[k])
                prob *= pk if m_next[k] == 1 else (1 - pk)
            T[i, j] = prob

    # Stationary distribution
    evals, evecs = np.linalg.eig(T.T)
    idx = np.argmin(np.abs(evals - 1.0))
    pi = np.real(evecs[:, idx])
    pi = np.abs(pi) / np.abs(pi).sum()

    # Qubit values
    qv = np.array([[m[k] for m in all_m] for k in range(n)], dtype=float)
    means = [float(pi @ qv[k]) for k in range(n)]
    variances = [float(pi @ (qv[k] ** 2) - means[k] ** 2) for k in range(n)]

    # Joint
    M = np.diag(pi) @ T

    # Temporal autocorrelation per qubit
    r_temp = []
    for k in range(n):
        v = qv[k]
        e_lag = sum(M[i, j] * v[i] * v[j]
                    for i in range(n_states) for j in range(n_states))
        cov = e_lag - means[k] ** 2
        r = float(cov / variances[k]) if variances[k] > 1e-12 else 0.0
        r_temp.append(r)

    # Nearest-neighbor spatial correlation
    r_spat = []
    for k in range(n):
        k2 = (k + 1) % n
        v1, v2 = qv[k], qv[k2]
        cov = float(pi @ (v1 * v2)) - means[k] * means[k2]
        denom = np.sqrt(variances[k] * variances[k2])
        r = float(cov / denom) if denom > 1e-12 else 0.0
        r_spat.append(r)

    # All-pairs spatial
    r_all_pairs = []
    for k1 in range(n):
        for k2 in range(k1 + 1, n):
            v1, v2 = qv[k1], qv[k2]
            cov = float(pi @ (v1 * v2)) - means[k1] * means[k2]
            denom = np.sqrt(variances[k1] * variances[k2])
            r = float(cov / denom) if denom > 1e-12 else 0.0
            r_all_pairs.append(r)

    # Exchangeability
    exch = all(abs(means[k] - means[0]) < 1e-8 and
               abs(variances[k] - variances[0]) < 1e-8
               for k in range(n))

    # Check if all post-feedback states have all qubits the same
    all_same = all(len(set(s)) <= 1 for s in reachable)

    mean_temp = float(np.mean(np.abs(r_temp)))
    mean_spat = float(np.mean(np.abs(r_all_pairs))) if r_all_pairs else 0.0

    return {
        "n_reachable": len(reachable),
        "all_same": all_same,
        "exchangeable": exch,
        "mean_temporal": mean_temp,
        "mean_spatial": mean_spat,
        "r_temp": r_temp,
        "r_spat_all": r_all_pairs,
        "means": means,
    }


def edge_label(edges, n):
    """Human-readable label for an edge set."""
    if not edges:
        return "NONE"
    parts = []
    for s, t in sorted(edges):
        if s == t:
            parts.append(f"{s}->{s}")
        else:
            parts.append(f"{s}->{t}")
    return ", ".join(parts)


def plot_scatter(results, theta_deg):
    """Scatter plot: temporal vs spatial correlation for all topologies.

    Highlights sameness topologies (red stars) and the FLAT/NONE topology
    (blue square).  Saves to topology_scatter.png in current directory.
    """
    if not HAS_PLOTS:
        print("  [plot_scatter] matplotlib not available, skipping plot.")
        return

    theta_rad = np.radians(theta_deg)
    cos2_bound = np.cos(theta_rad) ** 2

    # Separate categories
    x_gen, y_gen = [], []          # generic topologies
    x_same, y_same = [], []        # sameness topologies
    x_flat, y_flat = [], []        # FLAT (NONE) topology

    for r in results:
        xt = r["mean_temporal"]
        ys = r["mean_spatial"]
        is_sameness = (r["all_same"] and r["exchangeable"]
                       and r["mean_spatial"] > 0.001)
        if r["label"] == "NONE":
            x_flat.append(xt)
            y_flat.append(ys)
        elif is_sameness:
            x_same.append(xt)
            y_same.append(ys)
        else:
            x_gen.append(xt)
            y_gen.append(ys)

    fig, ax = plt.subplots(figsize=(7, 5))

    # Generic topologies
    ax.scatter(x_gen, y_gen, c="steelblue", alpha=0.5, s=18,
               edgecolors="none", label="Other topologies")

    # Sameness topologies
    ax.scatter(x_same, y_same, c="red", marker="*", s=120,
               edgecolors="darkred", linewidths=0.5, zorder=5,
               label=f"Sameness topologies ({len(x_same)})")

    # FLAT topology
    ax.scatter(x_flat, y_flat, c="royalblue", marker="s", s=90,
               edgecolors="navy", linewidths=0.8, zorder=5,
               label="FLAT (no feedback)")

    # cos^2(theta) bound
    xlims = ax.get_xlim()
    ax.axhline(cos2_bound, ls="--", color="gray", lw=1,
               label=rf"$\cos^2({theta_deg}°) = {cos2_bound:.3f}$")
    ax.set_xlim(xlims)

    ax.set_xlabel("Temporal autocorrelation")
    ax.set_ylabel("Spatial correlation")
    ax.set_title(rf"All 512 three-qubit topologies ($\theta={theta_deg}°$)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig("topology_scatter.png", dpi=200)
    plt.close(fig)
    print("  [plot_scatter] Saved topology_scatter.png")


def main():
    print("=" * 65)
    print("  FEEDBACK TOPOLOGY SEARCH")
    print("=" * 65)

    theta_deg = 60

    # ==========================================================
    # N=2: enumerate all topologies (4 edges, 16 topologies)
    # ==========================================================
    results_n3 = None          # will hold N=3 results for plotting

    for n in [2, 3]:
        all_edges = [(i, j) for i in range(n) for j in range(n)]
        n_edges = len(all_edges)
        n_topos = 2 ** n_edges

        print(f"\n{'=' * 65}")
        print(f"  N = {n}: {n_edges} possible edges, "
              f"{n_topos} topologies, theta = {theta_deg} deg")
        print(f"{'=' * 65}")

        results = []
        for mask in range(n_topos):
            edges = [all_edges[i] for i in range(n_edges) if mask & (1 << i)]
            res = analyze_topology(edges, n, theta_deg)
            res["edges"] = edges
            res["label"] = edge_label(edges, n)
            results.append(res)

        # Sort by spatial correlation (descending)
        results.sort(key=lambda r: -r["mean_spatial"])

        # Keep N=3 results for the scatter plot
        if n == 3:
            results_n3 = results

        # Print all topologies with spatial correlation > 0
        print(f"\n  Topologies with spatial correlation > 0.001:")
        print(f"  {'Label':<35} {'reach':>5} {'same':>5} {'exch':>5} "
              f"{'temporal':>9} {'spatial':>9}")
        print(f"  {'-' * 75}")
        count = 0
        for r in results:
            if r["mean_spatial"] > 0.001:
                same = "yes" if r["all_same"] else "no"
                exch = "yes" if r["exchangeable"] else "no"
                print(f"  {r['label']:<35} {r['n_reachable']:>5} "
                      f"{same:>5} {exch:>5} "
                      f"{r['mean_temporal']:>+9.5f} "
                      f"{r['mean_spatial']:>+9.5f}")
                count += 1
        print(f"  ({count} topologies)")

        # Print topologies that achieve "sameness" (all_same + exchangeable)
        sameness = [r for r in results
                    if r["all_same"] and r["exchangeable"]
                    and r["mean_spatial"] > 0.001]
        print(f"\n  Topologies with ALL-SAME + EXCHANGEABLE + spatial > 0:")
        print(f"  {'Label':<35} {'temporal':>9} {'spatial':>9}")
        print(f"  {'-' * 55}")
        for r in sameness:
            print(f"  {r['label']:<35} "
                  f"{r['mean_temporal']:>+9.5f} "
                  f"{r['mean_spatial']:>+9.5f}")
        print(f"  ({len(sameness)} topologies)")

        # Categorize ALL topologies
        categories = Counter()
        for r in results:
            key = (r["all_same"], r["exchangeable"],
                   r["mean_spatial"] > 0.001,
                   r["mean_temporal"] > 0.001)
            categories[key] += 1

        print(f"\n  CATEGORY CENSUS:")
        print(f"  {'all_same':>9} {'exch':>5} {'spatial':>8} "
              f"{'temporal':>9} {'count':>6}")
        print(f"  {'-' * 43}")
        for (s, e, sp, tp), cnt in sorted(categories.items(),
                                           key=lambda x: -x[1]):
            print(f"  {'yes' if s else 'no':>9} "
                  f"{'yes' if e else 'no':>5} "
                  f"{'yes' if sp else 'no':>8} "
                  f"{'yes' if tp else 'no':>9} {cnt:>6}")

    # Generate scatter plot for N=3 topologies
    if results_n3 is not None:
        plot_scatter(results_n3, theta_deg)

    # ==========================================================
    # N=4: too many topologies (2^16 = 65536), sample key ones
    # ==========================================================
    print(f"\n{'=' * 65}")
    print(f"  N = 4: SELECTED TOPOLOGIES, theta = {theta_deg} deg")
    print(f"{'=' * 65}")

    n = 4
    named_topos = {
        "NONE": [],
        "ALL_SELF": [(i, i) for i in range(n)],
        "RING": [(i, (i + 1) % n) for i in range(n)],
        "RING_REV": [((i + 1) % n, i) for i in range(n)],
        "ALL_TO_ALL": [(i, j) for i in range(n) for j in range(n)
                       if i != j],
        "ALL_TO_ALL+SELF": [(i, j) for i in range(n) for j in range(n)],
        "STAR_FROM_0": [(0, j) for j in range(n) if j != 0],
        "STAR_TO_0": [(j, 0) for j in range(n) if j != 0],
        "PAIRS": [(0, 1), (1, 0), (2, 3), (3, 2)],
        "COMPLETE_BIDIR": [(i, j) for i in range(n) for j in range(n)
                           if i != j],
    }

    print(f"\n  {'Label':<25} {'reach':>5} {'same':>5} {'exch':>5} "
          f"{'temporal':>9} {'spatial':>9}")
    print(f"  {'-' * 65}")
    for label, edges in named_topos.items():
        res = analyze_topology(edges, n, theta_deg)
        same = "yes" if res["all_same"] else "no"
        exch = "yes" if res["exchangeable"] else "no"
        print(f"  {label:<25} {res['n_reachable']:>5} "
              f"{same:>5} {exch:>5} "
              f"{res['mean_temporal']:>+9.5f} "
              f"{res['mean_spatial']:>+9.5f}")

    # ==========================================================
    # KEY QUESTION: what is the maximum spatial correlation
    # achievable by any topology at each N?
    # ==========================================================
    print(f"\n{'=' * 65}")
    print(f"  MAX SPATIAL CORRELATION BY N (theta = {theta_deg})")
    print(f"{'=' * 65}")

    for n in [2, 3]:
        all_edges = [(i, j) for i in range(n) for j in range(n)]
        n_edges = len(all_edges)

        best_spat = -1
        best_label = ""
        best_res = None

        for mask in range(2 ** n_edges):
            edges = [all_edges[i] for i in range(n_edges)
                     if mask & (1 << i)]
            res = analyze_topology(edges, n, theta_deg)
            if res["mean_spatial"] > best_spat:
                best_spat = res["mean_spatial"]
                best_label = edge_label(edges, n)
                best_res = res

        print(f"\n  N={n}: max spatial = {best_spat:.6f}")
        print(f"    Topology: {best_label}")
        print(f"    all_same: {best_res['all_same']}, "
              f"exchangeable: {best_res['exchangeable']}")
        print(f"    temporal: {best_res['mean_temporal']:.6f}")
        print(f"    N_reachable: {best_res['n_reachable']}")

    # For N=4, test all-to-all (can't enumerate all 2^16)
    n = 4
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    res = analyze_topology(edges, n, theta_deg)
    print(f"\n  N=4 ALL-TO-ALL: spatial = {res['mean_spatial']:.6f}")
    print(f"    all_same: {res['all_same']}, "
          f"exchangeable: {res['exchangeable']}")
    print(f"    temporal: {res['mean_temporal']:.6f}")
    print(f"    N_reachable: {res['n_reachable']}")

    # N=5
    n = 5
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    res = analyze_topology(edges, n, theta_deg)
    print(f"\n  N=5 ALL-TO-ALL: spatial = {res['mean_spatial']:.6f}")
    print(f"    all_same: {res['all_same']}, "
          f"exchangeable: {res['exchangeable']}")
    print(f"    temporal: {res['mean_temporal']:.6f}")
    print(f"    N_reachable: {res['n_reachable']}")

    # N=6
    n = 6
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    res = analyze_topology(edges, n, theta_deg)
    print(f"\n  N=6 ALL-TO-ALL: spatial = {res['mean_spatial']:.6f}")
    print(f"    all_same: {res['all_same']}, "
          f"exchangeable: {res['exchangeable']}")
    print(f"    temporal: {res['mean_temporal']:.6f}")
    print(f"    N_reachable: {res['n_reachable']}")

    print(f"\n{'=' * 65}")
    print(f"  Analysis complete.")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
