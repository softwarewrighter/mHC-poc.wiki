# Results (Apple Silicon / MLX)

This page summarizes the depth stress test results comparing Baseline, HC, and mHC **on Apple Silicon using MLX**.

> **Platform**: Apple Silicon M-series, MLX 0.30.3, Python 3.10
>
> For NVIDIA CUDA results, see [[CUDA-Results]].
> For cross-platform comparison, see [[Cross-Platform-Comparison]].

## Experiment Setup

```mermaid
flowchart LR
    subgraph Variants
        B[Baseline]
        H[HC]
        M[mHC]
    end

    subgraph Depths
        D12[12 layers]
        D24[24 layers]
        D48[48 layers]
    end

    subgraph Runs
        R1[9 total runs]
        R2[500 steps each]
        R3[Same seed]
    end

    Variants --> Runs
    Depths --> Runs
```

**Configuration:**
- d_model: 128
- n_heads: 4
- streams: 4 (HC/mHC)
- sinkhorn_iters: 20 (mHC)
- batch_size: 32
- lr: 0.001
- steps: 500

## Key Results

### Gain Proxy (log10 scale)

The gain proxy measures signal amplification through composed H_res matrices.

| Depth | Baseline | HC | mHC |
|-------|----------|-----|------|
| 12L | 0.0 | 7.0 | -0.5 |
| 24L | 0.0 | 14.4 | -0.6 |
| 48L | 0.0 | **27.3** | **-0.6** |

```mermaid
xychart-beta
    title "Gain Proxy vs Depth"
    x-axis [12, 24, 48]
    y-axis "log10(gain)" -5 --> 30
    line "HC" [7, 14.4, 27.3]
    line "mHC" [-0.5, -0.6, -0.6]
    line "Baseline" [0, 0, 0]
```

**Key insight:** HC amplification grows linearly with depth on a log scale (exponentially in raw terms), while mHC stays bounded.

### Final Loss

| Depth | Baseline | HC | mHC |
|-------|----------|-----|------|
| 12L | 1.78 | 0.0001 | 0.002 |
| 24L | 1.86 | 0.0001 | 0.0002 |
| 48L | 3.79 | **5.54** | **0.0002** |

**Key insight:** At 48 layers, HC becomes completely unstable (high loss), while mHC converges perfectly.

## Analysis by Depth

### 12 Layers

```mermaid
flowchart LR
    subgraph "12 Layers"
        B12["Baseline: Converges slowly"]
        H12["HC: Converges fast"]
        M12["mHC: Converges fast"]
    end
```

At shallow depth, all variants work. HC and mHC show faster convergence due to multi-stream expressiveness.

### 24 Layers

```mermaid
flowchart LR
    subgraph "24 Layers"
        B24["Baseline: Struggles"]
        H24["HC: Still works but gain growing"]
        M24["mHC: Works perfectly"]
    end
```

Baseline begins to struggle. HC still converges but gain proxy is already at 10^14.

### 48 Layers

```mermaid
flowchart LR
    subgraph "48 Layers - THE STRESS TEST"
        B48["Baseline: High loss, oscillating"]
        H48["HC: FAILED - loss 5.54, gain 10^27"]
        M48["mHC: SUCCESS - loss 0.0002, gain bounded"]
    end
```

This is where the difference becomes dramatic:
- **HC fails** with 10^27 amplification
- **mHC succeeds** with bounded gain

## What the Numbers Mean

### Gain Proxy Interpretation

```mermaid
flowchart TD
    GP["Gain Proxy Value"]

    subgraph Meaning
        N["Negative: Attenuation"]
        Z["Near 0: Identity-like"]
        P["Large positive: EXPLOSION"]
    end

    GP --> N
    GP --> Z
    GP --> P

    N --> Safe["Safe for training"]
    Z --> Safe
    P --> Unstable["Training will fail"]
```

| Value | Interpretation |
|-------|----------------|
| -1 to 1 | Healthy, near-identity behavior |
| 5-10 | Warning, amplification growing |
| 10+ | Critical, exponential explosion |
| 27 | Complete failure (HC at 48L) |

### Why HC Fails at Depth

```mermaid
flowchart TD
    subgraph "Per Layer"
        A["Small eigenvalue > 1"]
        B["Maybe 1.05x gain"]
    end

    subgraph "Compounded"
        C["1.05^12 = 1.8x (OK)"]
        D["1.05^24 = 3.2x (borderline)"]
        E["1.05^48 = 10.4x (trouble)"]
    end

    subgraph "Reality"
        F["HC eigenvalues can be >> 1"]
        G["1.5^48 = 10^8"]
        H["2^48 = 10^14"]
    end

    A --> C --> D --> E
    F --> G --> H
```

## Stability Comparison

### NaN/Inf Events

| Depth | Baseline | HC | mHC |
|-------|----------|-----|-----|
| 12L | 0 | 0 | 0 |
| 24L | 0 | 0 | 0 |
| 48L | 0 | Variable | 0 |

mHC maintains zero NaN events at all depths.

### Gradient Norm Behavior

The gradient norm comparison plot ([grad_norm_comparison.png](../blob/main/docs/images/grad_norm_comparison.png)) shows gradient health across all variants and depths.

```mermaid
flowchart LR
    subgraph "Healthy Gradients"
        H1["Bounded magnitude"]
        H2["Smooth decay over training"]
        H3["Low variance"]
    end

    subgraph "Unhealthy Gradients"
        U1["Spikes and oscillations"]
        U2["High variance"]
        U3["Erratic behavior"]
    end

    Baseline --> H1
    mHC --> H1
    HC48["HC at 48L"] --> U1
```

| Depth | Baseline | HC | mHC |
|-------|----------|-----|------|
| 12L | Stable, decaying | Stable | Stable |
| 24L | Stable, decaying | Higher variance | Stable |
| 48L | Stable, decaying | **Erratic, spiky** | **Stable** |

### Why Gradient Norm Matters

```mermaid
flowchart TD
    GN["Gradient Norm"]

    subgraph Healthy
        H1["Consistent updates"]
        H2["Reliable learning"]
        H3["Convergence"]
    end

    subgraph Unhealthy
        U1["Inconsistent updates"]
        U2["Training instability"]
        U3["Failure to converge"]
    end

    GN -->|"Stable"| Healthy
    GN -->|"Erratic"| Unhealthy
```

The gradient norm is a direct measure of backpropagation health:
- **Stable gradients** = parameters update consistently = model learns
- **Erratic gradients** = updates are unpredictable = training fails
- **Vanishing gradients** = no updates = no learning

**mHC achieves the best of both worlds**: multi-stream expressiveness (unlike baseline) with stable gradient flow (unlike HC).

## Visual Summary

```mermaid
flowchart TD
    subgraph "The mHC Advantage"
        direction TB

        Problem["Problem: Deep multi-stream residuals can explode"]
        Solution["Solution: Doubly stochastic constraint"]
        Result["Result: Stable training at any depth"]

        Problem --> Solution --> Result
    end

    subgraph "Quantified"
        HC48["HC at 48L: 10^27 gain, loss 5.54"]
        mHC48["mHC at 48L: 10^-0.6 gain, loss 0.0002"]
    end

    Result --> mHC48
```

## Reproducing Results

```bash
# Generate configs
python scripts/gen_variant_configs.py

# Run all experiments
bash scripts/run_depth_sweep.sh

# View plots
open runs/*/plots/loss.png
open runs/*/plots/gain_proxy.png
```

## Conclusion

The depth stress test demonstrates:

1. **HC is expressive but unstable** - works at shallow depth, fails at 48 layers
2. **mHC is expressive AND stable** - maintains HC's multi-stream benefits with bounded behavior
3. **The doubly stochastic constraint works** - mathematically guarantees no amplification

## Related Pages

- [[Algorithm]] - How mHC achieves stability
- [[Model-Variants]] - Implementation differences
- [[Training-Pipeline]] - How experiments run
- [[CUDA-Results]] - Results on NVIDIA CUDA
- [[Cross-Platform-Comparison]] - Apple vs CUDA comparison
