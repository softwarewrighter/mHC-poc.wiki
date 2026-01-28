# History

This page traces the evolution from early neural networks to mHC, explaining why each advancement was needed.

## Timeline Overview

```mermaid
flowchart LR
    S["1960s: Sigmoid"]
    R["2010: ReLU"]
    Res["2016: ResNet"]
    HC["2025: HC"]
    mHC["2026: mHC"]

    S -->|"Vanishing gradients"| R
    R -->|"Still depth-limited"| Res
    Res -->|"Limited expressiveness"| HC
    HC -->|"Unstable at depth"| mHC
```

## The Sigmoid Era (Pre-2010)

Early neural networks used **sigmoid** activation:

```
sigmoid(x) = 1 / (1 + exp(-x))
```

```mermaid
flowchart TD
    subgraph Properties
        P1["Output: 0 to 1"]
        P2["Smooth, differentiable"]
        P3["Max derivative: 0.25"]
    end

    subgraph Problem["The Fatal Flaw"]
        G1["Layer N gradient"]
        G2["x 0.25"]
        G3["Layer N-1 gradient"]
        G4["x 0.25"]
        G5["..."]
        G6["Layer 1: gradient near 0"]

        G1 --> G2 --> G3 --> G4 --> G5 --> G6
    end
```

**The math:** After 10 layers, gradients shrink by `0.25^10 = 10^-6`. Earlier layers receive essentially zero gradient and cannot learn.

This **vanishing gradient problem** limited networks to ~5 layers.

## ReLU (2010)

**Rectified Linear Unit** - a simple but powerful fix:

```
ReLU(x) = max(0, x)
```

```mermaid
flowchart LR
    subgraph "ReLU Behavior"
        Neg["x < 0"] --> Zero["Output: 0"]
        Pos["x > 0"] --> Same["Output: x"]
    end

    subgraph "Gradient"
        GNeg["x < 0: gradient = 0"]
        GPos["x > 0: gradient = 1"]
    end
```

### Why ReLU Helps

| Aspect | Sigmoid | ReLU |
|--------|---------|------|
| Max gradient | 0.25 | 1.0 |
| After 10 layers | 10^-6 | 1.0 (if all positive) |
| Computation | Expensive (exp) | Cheap (max) |

ReLU enabled training ~20 layer networks, but depth was still limited by gradient degradation through the network path.

### ReLU Today

ReLU variants are still used, but modern transformers typically use **GELU** (Gaussian Error Linear Unit) which is smoother:

```python
# This repo uses GELU in transformer blocks
nn.GELU()
```

## ResNet / Skip Connections (2016)

**Paper:** He et al., ["Deep Residual Learning for Image Recognition"](https://arxiv.org/abs/1512.03385) (CVPR 2016)

The breakthrough: instead of learning `H(x)`, learn the **residual** `F(x) = H(x) - x`:

```
output = F(x) + x
```

```mermaid
flowchart LR
    subgraph Before_ResNet["Before ResNet"]
        X1[x] --> F1[F] --> Y1[output]
    end

    subgraph ResNet["ResNet"]
        X2[x] --> F2[F]
        F2 --> Add((+))
        X2 --> Add
        Add --> Y2[output]
    end
```

### Why Skip Connections Work

```mermaid
flowchart TD
    subgraph "Gradient Flow"
        Back["Backprop signal"]
        Through["Through F: can shrink"]
        Skip["Through skip: passes directly"]
        Both["Both paths available"]

        Back --> Through
        Back --> Skip
        Through --> Both
        Skip --> Both
    end
```

1. **Identity is easy**: If optimal transform is "do nothing", just learn F(x) = 0
2. **Gradient highway**: Gradients flow directly through skip connection
3. **Additive, not multiplicative**: Each layer adds rather than multiplies

### Impact

- Enabled 152-layer networks (vs ~20 before)
- Won ImageNet 2015
- Became standard for all deep networks
- Transformers (2017) adopted skip connections as core component

## Hyper-Connections (2025)

**Paper:** Zhu et al., ["Hyper-Connections"](https://arxiv.org/abs/2409.19606)

Observation: single-stream residuals limit expressiveness. Solution: **S parallel streams** with learned mixing.

```mermaid
flowchart TD
    subgraph Standard_Residual["Standard Residual"]
        X1["x single stream"]
        F1["F transform"]
        Add1((+))
        Y1["x + F"]

        X1 --> F1 --> Add1
        X1 --> Add1
        Add1 --> Y1
    end

    subgraph Hyper_Connections["Hyper-Connections"]
        X2["x S streams"]
        HPre["H_pre mix"]
        F2["F merged"]
        HPost["H_post mix"]
        HRes["H_res mix"]
        Add2((+))
        Y2["S streams out"]

        X2 --> HPre --> F2 --> HPost --> Add2
        X2 --> HRes --> Add2
        Add2 --> Y2
    end
```

### Benefits

- Different streams can specialize
- Network learns optimal routing
- More capacity without more depth

### The Problem

HC's mixing matrices are **unconstrained**. If H_res amplifies slightly each layer:

```mermaid
flowchart LR
    L1["Layer 1: 1.1x"]
    L10["Layer 10: 2.6x"]
    L48["Layer 48: 97x"]
    Boom["EXPLOSION"]

    L1 --> L10 --> L48 --> Boom
```

Even 10% gain per layer: `1.1^48 = 97x` amplification leads to NaNs and training failure.

## mHC (2026)

**Paper:** "Manifold-Constrained Hyper-Connections" ([arXiv:2512.24880](https://arxiv.org/abs/2512.24880))

The insight: constrain H_res to be **doubly stochastic** (rows AND columns sum to 1).

```mermaid
flowchart TD
    subgraph "HC"
        HCres["H_res: positive but unbounded"]
        HCgain["Can amplify signals"]
        HCfail["Fails at depth"]

        HCres --> HCgain --> HCfail
    end

    subgraph "mHC"
        mHCres["H_res: doubly stochastic"]
        mHCbound["Eigenvalues bounded by 1"]
        mHCstable["Stable at any depth"]

        mHCres --> mHCbound --> mHCstable
    end
```

### The Sinkhorn-Knopp Projection

Converts any positive matrix to doubly stochastic:

```
1. A = exp(learned_logits)
2. Repeat K times:
   - Normalize rows to sum to 1
   - Normalize columns to sum to 1
3. Result: doubly stochastic matrix
```

This 1967 algorithm ([Sinkhorn & Knopp](https://msp.org/pjm/1967/21-2/p14.xhtml)) finds new life in deep learning.

### Results at 48 Layers

| Metric | HC | mHC |
|--------|-----|------|
| Gain proxy | 10^27 | 10^-0.6 |
| Final loss | 5.54 (failed) | 0.0002 (converged) |
| NaN events | Yes | No |

## Summary: Each Step Solved a Problem

```mermaid
flowchart TD
    subgraph Problems
        P1["Vanishing gradients"]
        P2["Depth still limited"]
        P3["Single stream limits capacity"]
        P4["Multi-stream can explode"]
    end

    subgraph Solutions
        S1["ReLU: gradient = 1"]
        S2["ResNet: skip connections"]
        S3["HC: parallel streams"]
        S4["mHC: doubly stochastic"]
    end

    P1 --> S1
    P2 --> S2
    P3 --> S3
    P4 --> S4
```

| Year | Innovation | Problem Solved | New Limit |
|------|------------|----------------|-----------|
| 1960s | Sigmoid | Smooth activation | ~5 layers |
| 2010 | ReLU | Vanishing gradients | ~20 layers |
| 2016 | ResNet | Gradient flow | ~150 layers (single stream) |
| 2025 | HC | Expressiveness | Unstable at depth |
| 2026 | mHC | Stability | None known |

## Related Pages

- [[Algorithm]] - How mHC works in detail
- [[Model-Variants]] - Implementation comparison
- [[Results]] - Experimental evidence

## References

1. He, K., et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
2. Sinkhorn, R., & Knopp, P. (1967). [Concerning nonnegative matrices and doubly stochastic matrices](https://msp.org/pjm/1967/21-2/p14.xhtml). Pacific Journal of Mathematics, 21(2), 343-348.
3. Zhu, Y., et al. (2025). [Hyper-Connections](https://arxiv.org/abs/2409.19606). arXiv.
4. Manifold-Constrained Hyper-Connections (2026). [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
