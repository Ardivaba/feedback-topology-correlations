# Feedback Topology Determines Spatial Correlation in Noisy Qubit Systems

Code, data, and paper for the study of how measurement feedback topology controls the correlation structure of repeatedly measured qubit systems.

## Main Results

1. **cos²(θ) bound**: The maximum spatial correlation achievable by any feedback topology on N qubits prepared with RY(θ) is cos²(θ). Derived analytically for two-reachable-state topologies, verified exhaustively for all N=2 (16) and N=3 (512) topologies.

2. **ALL-TO-ALL feedback**: The complete feedback graph without self-loops collapses the post-feedback state space to {|00...0⟩, |11...1⟩}. For odd N, the stationary distribution gives α=1/2 and exactly saturates the cos²(θ) bound. For even N, the deviation vanishes exponentially with N.

3. **Hardware verification**: The cos²(θ) curve shape confirmed on IBM Quantum (ibm_fez) for N=3 ALL-TO-ALL at 5 angles (30°, 45°, 60°, 90°, 120°) with uniform ~75% noise attenuation.

4. **Topology classification**: Exhaustive enumeration of all 512 three-qubit feedback topologies. Only 7 achieve "sameness" (exchangeability + nonzero spatial correlation + all-same reachable states).

## Repository Structure

```
paper/
  main.tex                 LaTeX paper (revtex4-2, arXiv-ready)
  main.bib                 Bibliography (13 references)
src/
  analysis/                CPU-only analysis scripts
    topology_search.py       Exhaustive topology enumeration (N=2,3)
    correlation_bound.py     cos²(θ) bound derivation and verification
  experiments/             IBM Quantum hardware experiments
    alltoall_test.py         N=3 ALL-TO-ALL, 5 angles on ibm_fez
data/
  results/                 Result JSON files
plots/                     Generated figures (PNG)
```

## Quick Start

### CPU-only analysis (no IBM account needed)

```bash
pip install numpy scipy matplotlib

# Verify the cos²(θ) bound
python src/analysis/correlation_bound.py

# Enumerate all feedback topologies and generate scatter plot
python src/analysis/topology_search.py
```

### Hardware experiment (requires IBM Quantum account)

```bash
pip install -r requirements.txt

# Set your IBM Quantum token
export QISKIT_IBM_TOKEN=your_token_here

# Run the main experiment
python src/experiments/alltoall_test.py
```

Get your token at [quantum.ibm.com](https://quantum.ibm.com).

## Framework

**Setup.** N qubits undergo repeated rounds of: (1) RY(θ) rotation, (2) computational-basis measurement, (3) classically conditioned feedback. A directed graph G defines the feedback rule: an edge i → j means "if qubit i is measured |1⟩, flip qubit j." The post-feedback state is

```
sⱼ = mⱼ ⊕ ⊕_{i ∈ Fⱼ} mᵢ
```

where Fⱼ = {i : (i,j) ∈ G} is the feedback set of qubit j. Since the post-feedback state is always a computational basis state, the full dynamics is a classical Markov chain on {0,1}^N.

**Transition probabilities.** Each qubit's measurement probability depends on its prior state:

```
P(m=1 | s=0) = sin²(θ/2) ≡ p
P(m=1 | s=1) = cos²(θ/2) ≡ q = 1-p
```

Note p + q = 1 and q − p = cos θ.

## Derivation of the cos²(θ) Bound

### Step 1: Two-reachable-state reduction

The strongest spatial correlations arise when the feedback topology collapses the reachable state space to exactly {|00...0⟩, |11...1⟩}. The Markov chain then reduces to a two-state chain:

```
         ┌─────┐   a   ┌─────┐
         │00...0│──────▶│11...1│
         │      │◀──────│      │
         └─────┘   b   └─────┘
```

with stationary probability α = b/(a+b) on |00...0⟩.

### Step 2: Joint measurement statistics

In state |00...0⟩, each qubit independently measures 1 with probability p. In state |11...1⟩, each qubit independently measures 1 with probability q. In the stationary state:

```
Marginal:   μ = αp + (1−α)q
Joint:      ⟨mᵢmⱼ⟩ = αp² + (1−α)q²
```

### Step 3: Spatial correlation formula

The Pearson correlation between any two qubits is:

```
              ⟨mᵢmⱼ⟩ − μ²       α(1−α)(p−q)²
r_spatial = ─────────────── = ─────────────────
                μ(1−μ)             μ(1−μ)
```

The numerator simplifies because αp² + (1−α)q² − [αp + (1−α)q]² = α(1−α)(p−q)².

### Step 4: Maximization over α

Both α(1−α) and μ(1−μ) are maximized at their respective midpoints. At α = 1/2:

```
μ = (p+q)/2 = 1/2

              (1/4)(p−q)²
r_spatial = ───────────── = (p−q)² = cos²θ
                 1/4
```

The critical point α = 1/2 simultaneously maximizes the numerator α(1−α) = 1/4 and minimizes the denominator μ(1−μ) = 1/4, yielding the global maximum. For any other α, r_spatial < cos²θ.

### Step 5: ALL-TO-ALL feedback saturates the bound

For the ALL-TO-ALL topology (complete graph without self-loops), the feedback rule is sⱼ = mⱼ ⊕ ⊕_{i≠j} mᵢ. The post-feedback state depends only on the parity of the Hamming weight:

```
|m| even  →  |00...0⟩
|m| odd   →  |11...1⟩
```

The transition probabilities are:

```
a = P(odd |m| from |0⟩^N)  = [1 − cos^N(θ)] / 2
b = P(even |m| from |1⟩^N) = [1 + (−cos θ)^N] / 2
```

For odd N: a = b, so α = 1/2 exactly and r_spatial = cos²θ.
For even N: α = (1 + cos^N θ)/2 > 1/2, but the deviation vanishes exponentially with N.

### Step 6: Temporal autocorrelation = cos^N(θ)

Given m_j=1 in system state s, the next system state is |11...1⟩ when the other N−1 qubits have even parity sum. For odd N, N−1 is even, so (1−2p)^{N−1} = (−cosθ)^{N−1} = cos^{N−1}θ. The conditional expectation

```
E[m_j(t+1) | m_j(t)=1, s] = (1 + cos^N θ) / 2
```

is the **same** for both system states. Therefore:

```
E[m_j(t) · m_j(t+1)] = (1 + cos^N θ) / 4
Cov = cos^N θ / 4
r_temporal = cos^N θ
```

This gives a clean separation:

| | Formula | N=3, θ=60° | N=5, θ=60° |
|---|---------|------------|------------|
| Spatial | cos²θ | 0.250 | 0.250 |
| Temporal | cos^N θ | 0.125 | 0.031 |
| FLAT temporal | cos θ | 0.500 | 0.500 |

Spatial correlation is **constant in N**. Temporal autocorrelation **decays exponentially** with N. Feedback converts temporal into spatial correlation.

## Hardware Results (ibm_fez, N=3 ALL-TO-ALL)

| θ | cos²(θ) | Theory | Hardware | hw/theory |
|---|---------|--------|----------|-----------|
| 30° | 0.750 | 0.750 | 0.562 | 0.749 |
| 45° | 0.500 | 0.500 | 0.384 | 0.768 |
| 60° | 0.250 | 0.250 | 0.192 | 0.769 |
| 90° | 0.000 | 0.000 | 0.002 | --- |
| 120° | 0.250 | 0.250 | 0.171 | 0.685 |

## License

MIT
