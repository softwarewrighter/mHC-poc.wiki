# Related Work

This page documents related implementations and experiments.

## residuals-and-mHC Fork

A fork at [github.com/weagan/residuals-and-mHC](https://github.com/weagan/residuals-and-mHC) provides a Colab notebook comparing residual variants on CIFAR-10 image classification.

### Variants Compared

```mermaid
flowchart TD
    subgraph Plain["Plain (No Residual)"]
        P1[x] --> P2["Conv Block"]
        P2 --> P3[output]
    end

    subgraph Residual["Residual (Single Skip)"]
        R1[x] --> R2["Conv Block"]
        R2 --> R3((+))
        R1 --> R3
        R3 --> R4[output]
    end

    subgraph mHC4["mHC-4 (4-way Mixing)"]
        M1["x, h_{i-1}, h_{i-2}"]
        M2["Conv Block F(x)"]
        M3["Sinkhorn Mixing"]
        M4[output]

        M1 --> M2
        M1 --> M3
        M2 --> M3
        M3 --> M4
    end
```

### Results (10 epochs, 25 blocks, CIFAR-10)

| Model | Parameters | Best Val Acc |
|-------|------------|--------------|
| Plain | 1,852,106 | 28.00% |
| Residual | 1,852,106 | 36.50% |
| mHC-4 | 1,879,931 | 36.00% |

### Key Findings

1. **No residual is significantly worse** - Plain network achieves only 28% vs 36.5% for Residual (+8.5% gap)

2. **mHC-4 matches Residual** - Despite more complex mixing, mHC-4 achieves comparable accuracy

3. **Parameter efficiency** - mHC-4 adds only ~28K parameters (1.5%) for the mixing matrices

### Comparison with mHC-poc

| Aspect | mHC-poc | residuals-and-mHC |
|--------|---------|-------------------|
| Architecture | Transformer | CNN |
| Dataset | Synthetic tokens | CIFAR-10 |
| Task | Next-token prediction | Image classification |
| Focus | Stability at depth | Accuracy |
| Depth tested | 12/24/48 layers | 25 blocks |
| Connections | 2 (F(x), x) | 4 (F(x), x, h_{i-1}, h_{i-2}) |

### mHC-4 Architecture Details

The fork's mHC-4 block includes:

```mermaid
flowchart TD
    subgraph Inputs
        Fx["F(x) - transformed"]
        X["x - current input"]
        H1["h_{i-1} - previous output"]
        H2["h_{i-2} - 2 steps back"]
    end

    subgraph Mixing
        Static["Static weights (learned)"]
        Dynamic["Dynamic weights (input-dependent)"]
        Alpha["Gating factor alpha"]
        Sinkhorn["Sinkhorn-Knopp projection"]
    end

    subgraph Output
        Combine["Weighted sum"]
        Result["Block output"]
    end

    Fx --> Combine
    X --> Combine
    H1 --> Combine
    H2 --> Combine

    Static --> Sinkhorn
    Dynamic --> Sinkhorn
    Alpha --> Sinkhorn
    Sinkhorn --> Combine
    Combine --> Result
```

**Key features:**
- Multi-hop connections (not just current layer)
- Dynamic/static mixing with learnable gating
- Alpha initialized small (0.01) and learned
- Full Birkhoff Polytope constraint

### Future Work

These experiments suggest adding to mHC-poc:

1. **No-residual variant** - To demonstrate why skip connections matter
2. **Multi-hop connections** - h_{i-1}, h_{i-2} in addition to current layer
3. **Dynamic gating** - Input-dependent mixing weights

## Original Papers

| Paper | Focus | Link |
|-------|-------|------|
| ResNet (2016) | Skip connections | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) |
| Sinkhorn-Knopp (1967) | Doubly stochastic projection | [Pacific J. Math](https://msp.org/pjm/1967/21-2/p14.xhtml) |
| Hyper-Connections (2025) | Multi-stream residuals | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) |
| mHC (2026) | Manifold constraint | [arXiv:2512.24880](https://arxiv.org/abs/2512.24880) |

## Related Pages

- [[History]] - Evolution of residual techniques
- [[Algorithm]] - Sinkhorn-Knopp details
- [[Model-Variants]] - mHC-poc implementations
