# Model Variants

This page compares the three model variants implemented in this repository.

## Overview

```mermaid
flowchart LR
    subgraph Baseline["Baseline"]
        B1["x + F"]
        B2["Single stream"]
    end

    subgraph HC["HC"]
        H1["H_res * x + F_mixed"]
        H2["Unconstrained"]
    end

    subgraph mHC["mHC"]
        M1["Sinkhorn H_res * x + F_mixed"]
        M2["Doubly stochastic"]
    end
```

## Comparison Table

| Aspect | Baseline | HC | mHC |
|--------|----------|-----|-----|
| Streams | 1 | S (default 4) | S (default 4) |
| Residual constraint | None | Positive only | Doubly stochastic |
| Can amplify? | No | Yes | No |
| Stability at depth | Good | Poor | Good |
| Expressiveness | Low | High | High |
| Parameters | Base | +3 SxS per layer | +3 SxS per layer |

## Shared Multi-Stream Architecture (HC and mHC)

Both HC and mHC share the same multi-stream flow. The **only difference** is how H_res is constrained.

```mermaid
flowchart TD
    subgraph MultiStream["HC / mHC Architecture"]
        Embed[Embedding + Pos]
        Tile["Tile to S=4 streams"]
        Embed --> Tile

        subgraph Layer["Per Layer"]
            HPre["H_pre: softmax_row"]
            Merge["Mean merge streams"]
            Block["Transformer Block"]
            Broadcast["Broadcast to S streams"]
            HPost["H_post^T: softmax_row"]
            HRes["H_res: THE KEY DIFFERENCE"]

            X[x] --> HPre --> Merge --> Block --> Broadcast --> HPost
            X --> HRes
            HPost --> Plus((+))
            HRes --> Plus
            Plus --> XNext[x_next]
        end

        Tile --> Layer
        Layer --> MeanFinal["Mean across streams"]
        MeanFinal --> LN[LayerNorm]
        LN --> Head[Linear Head]
    end
```

### The Key Difference: H_res Constraint

| Variant | H_res Mode | Effect |
|---------|-----------|--------|
| **HC** | `softplus` (unconstrained) | Can have eigenvalues > 1, amplifies signals |
| **mHC** | `doubly_stochastic` (Sinkhorn) | Eigenvalues bounded by 1, no amplification |

## Baseline Model

The simplest variant - standard single-stream residual connections.

```mermaid
flowchart TD
    subgraph TinyLM_Baseline["TinyLM Baseline"]
        Embed[Embedding + Pos]

        subgraph Blocks["N Transformer Blocks"]
            Block1["Block: x = x + F"]
            Block2["Block: x = x + F"]
            BlockN["Block: x = x + F"]
            Block1 --> Block2
            Block2 --> BlockN
        end

        Embed --> Blocks
        Blocks --> LN[LayerNorm]
        LN --> Head[Linear Head]
    end
```

**Code:** [model_baseline.py](../blob/main/mlx/src/model_baseline.py)

**Characteristics:**
- Stable (cannot amplify)
- Limited expressiveness (single stream)
- At 48 layers: loss ~3.79 (slow convergence)

## Visual Comparison: Residual Path

```mermaid
flowchart TB
    subgraph Baseline
        XB[x] --> FB[F]
        FB --> AddB((+))
        XB --> AddB
        AddB --> YB["x + F"]
    end

    subgraph HC
        XH[x] --> FH["F_mixed"]
        FH --> AddH((+))
        XH --> HresH["H_res * x"]
        HresH --> AddH
        AddH --> YH["Can explode!"]
    end

    subgraph mHC
        XM[x] --> FM["F_mixed"]
        FM --> AddM((+))
        XM --> HresM["Sinkhorn * x"]
        HresM --> AddM
        AddM --> YM["Always bounded"]
    end
```

## Mixing Matrix Modes

```mermaid
flowchart LR
    Logits["Learned Logits"]

    subgraph softplus["softplus - HC"]
        SP1["exp of logits"]
        SP2["Positive unbounded"]
        SP1 --> SP2
    end

    subgraph softmax["softmax_row - H_pre/H_post"]
        SR1["softmax per row"]
        SR2["Rows sum to 1"]
        SR1 --> SR2
    end

    subgraph doubly["doubly_stochastic - mHC"]
        DS1["exp then Sinkhorn"]
        DS2["Rows AND cols = 1"]
        DS1 --> DS2
    end

    Logits --> SP1
    Logits --> SR1
    Logits --> DS1
```

## Code References

**Baseline:** [model_baseline.py](../blob/main/mlx/src/model_baseline.py)
```python
for blk in self.blocks:
    x = blk(x)  # Residual inside block: x + F
```

**HC:** [model_hc.py](../blob/main/mlx/src/model_hc.py)
```python
self.H_res = [StreamMix(streams, mode="softplus") for _ in range(n_layers)]
```

**mHC:** [model_mhc.py](../blob/main/mlx/src/model_mhc.py)
```python
self.H_res = [StreamMix(streams, mode="doubly_stochastic",
              sinkhorn_iters=sinkhorn_iters) for _ in range(n_layers)]
```

## Results at 48 Layers

| Variant | Final Loss | Gain Proxy | Status |
|---------|-----------|------------|--------|
| Baseline | 3.79 | 0.0 | Slow but stable |
| HC | 5.54 | 10^27 | Failed |
| mHC | 0.0002 | 10^-0.6 | Converged perfectly |

## When to Use Each

| Variant | Use Case |
|---------|----------|
| **Baseline** | Simple tasks, shallow networks, debugging |
| **HC** | When you need expressiveness and can tune carefully |
| **mHC** | Deep networks (24+ layers), production training |

## Related Pages

- [[Architecture]] - System architecture
- [[Algorithm]] - The mHC algorithm details
- [[Results]] - Full performance comparison
