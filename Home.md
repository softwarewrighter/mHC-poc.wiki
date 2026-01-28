# mHC-POC Wiki

Welcome to the **mHC (Manifold-Constrained Hyper-Connections)** Proof of Concept wiki.

This repository demonstrates a technique for stabilizing deep Transformer training by constraining residual connections, based on [arXiv:2512.24880](https://arxiv.org/abs/2512.24880).

## Quick Navigation

### Wiki Pages

| Page | Description |
|------|-------------|
| [[History]] | Evolution from Sigmoid to ReLU to ResNet to mHC |
| [[Architecture]] | System architecture with diagrams |
| [[Algorithm]] | The mHC algorithm and Sinkhorn-Knopp projection |
| [[Model-Variants]] | Comparison of Baseline, HC, and mHC |
| [[Dataset]] | Synthetic incrementing token dataset |
| [[Training-Pipeline]] | Training loop and metrics |
| [[Results]] | Depth stress test results |
| [[Related-Work]] | Fork comparisons and papers |

### Documentation (in repo)

| Doc | Description |
|-----|-------------|
| [ELI4 Explanation](../blob/main/docs/eli4-mHC.md) | Simple analogy-based explanation (start here!) |
| [ELI5 Explanation](../blob/main/docs/eli5-mHC.md) | Technical explanation with implementation details |
| [History](../blob/main/docs/history.md) | Evolution from ResNet to HC to mHC |

## What is mHC?

mHC solves a key problem in deep neural networks: **signal amplification through residual connections**.

Standard Hyper-Connections (HC) use multiple parallel "streams" for residuals, which can amplify signals exponentially across depth. mHC constrains the mixing matrices to be **doubly stochastic**, preventing runaway amplification.

```mermaid
flowchart LR
    subgraph Problem
        A[Input] --> B[Layer 1]
        B --> C[Layer 2]
        C --> D[...]
        D --> E[Layer N]
        E --> F[Exploded Output]
    end

    subgraph Solution
        G[Input] --> H[Layer 1 + mHC]
        H --> I[Layer 2 + mHC]
        I --> J[...]
        J --> K[Layer N + mHC]
        K --> L[Stable Output]
    end
```

## Key Results

At 48 layers:
- **HC**: Gain proxy of 10^27, loss stuck at 5.54
- **mHC**: Gain proxy of 10^-0.6, loss converges to 0.0002

## Repository Structure

```
mHC-poc/
├── mlx/src/           # MLX implementation
│   ├── mhc.py         # Core mHC algorithm
│   ├── model_baseline.py
│   ├── model_hc.py
│   └── model_mhc.py
├── scripts/           # Training scripts
└── docs/              # Documentation
```

See the [README](../blob/main/README.md) for setup instructions.
