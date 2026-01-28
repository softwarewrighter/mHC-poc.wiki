# Model Variants

This page compares the three model variants implemented in this repository.

## Overview

```mermaid
flowchart TB
    subgraph Baseline["Baseline (Single Stream)"]
        B1["x + F(x)"]
    end

    subgraph HC["HC (Multi-Stream Unconstrained)"]
        H1["H_res * x + H_post^T * F(H_pre * x)"]
        H2["H_res: softplus (can amplify)"]
    end

    subgraph mHC["mHC (Multi-Stream Constrained)"]
        M1["H_res * x + H_post^T * F(H_pre * x)"]
        M2["H_res: doubly stochastic (bounded)"]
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

## Baseline Model

The simplest variant with standard residual connections.

### Architecture

```mermaid
flowchart TD
    subgraph "TinyLM (Baseline)"
        Embed[Embedding]
        Pos[Positional Encoding]
        Embed --> Add1((+))
        Pos --> Add1

        subgraph Blocks["N Transformer Blocks"]
            Block1[Block 1: x = x + F(x)]
            Block2[Block 2: x = x + F(x)]
            BlockN[Block N: x = x + F(x)]
            Block1 --> Block2
            Block2 --> BlockN
        end

        Add1 --> Blocks
        Blocks --> LN[LayerNorm]
        LN --> Head[Linear Head]
    end
```

### Code Reference

From [model_baseline.py](../blob/main/mlx/src/model_baseline.py):

```python
def __call__(self, tokens):
    x = self.embed(tokens) + self.pos[:T]
    for blk in self.blocks:
        x = blk(x)  # Simple residual inside block
    x = self.ln_f(x)
    return self.head(x)
```

### Characteristics

- **Stable**: Cannot amplify signals
- **Limited**: Single-stream residual limits expressiveness
- **At 48 layers**: Converges slowly, loss around 3.79

## HC Model (Hyper-Connections)

Multi-stream residuals with unconstrained mixing.

### Architecture

```mermaid
flowchart TD
    subgraph "TinyLM_HC"
        Embed[Embedding + Pos]
        Tile["Tile to S=4 streams"]
        Embed --> Tile

        subgraph Layer["Per Layer"]
            HPre["H_pre: softmax_row"]
            Merge["Mean merge streams"]
            Block["Transformer Block"]
            Broadcast["Broadcast to S streams"]
            HPost["H_post^T: softmax_row"]
            HRes["H_res: softplus (UNCONSTRAINED)"]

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

### Code Reference

From [model_hc.py](../blob/main/mlx/src/model_hc.py):

```python
# Unconstrained residual mixer
self.H_res = [StreamMix(streams, mode="softplus") for _ in range(n_layers)]
```

### Characteristics

- **Expressive**: Multiple streams can specialize
- **Unstable**: H_res can have eigenvalues > 1
- **At 48 layers**: Loss stuck at 5.54, gain proxy 10^27

## mHC Model (Manifold-Constrained)

Multi-stream residuals with doubly stochastic constraint.

### Architecture

```mermaid
flowchart TD
    subgraph "TinyLM_mHC"
        Embed[Embedding + Pos]
        Tile["Tile to S=4 streams"]
        Embed --> Tile

        subgraph Layer["Per Layer"]
            HPre["H_pre: softmax_row"]
            Merge["Mean merge streams"]
            Block["Transformer Block"]
            Broadcast["Broadcast to S streams"]
            HPost["H_post^T: softmax_row"]
            HRes["H_res: DOUBLY STOCHASTIC"]
            Sinkhorn["Sinkhorn-Knopp K=20"]

            X[x] --> HPre --> Merge --> Block --> Broadcast --> HPost
            X --> HRes
            HRes --> Sinkhorn
            HPost --> Plus((+))
            Sinkhorn --> Plus
            Plus --> XNext[x_next]
        end

        Tile --> Layer
        Layer --> MeanFinal["Mean across streams"]
        MeanFinal --> LN[LayerNorm]
        LN --> Head[Linear Head]
    end
```

### Code Reference

From [model_mhc.py](../blob/main/mlx/src/model_mhc.py):

```python
# Doubly stochastic residual mixer
self.H_res = [StreamMix(streams, mode="doubly_stochastic",
              sinkhorn_iters=sinkhorn_iters) for _ in range(n_layers)]
```

### Characteristics

- **Expressive**: Same multi-stream benefits as HC
- **Stable**: Doubly stochastic guarantees bounded eigenvalues
- **At 48 layers**: Loss converges to 0.0002, gain proxy 10^-0.6

## Visual Comparison: Residual Path

```mermaid
flowchart TB
    subgraph Baseline
        XB[x] --> FB["F(x)"]
        FB --> AddB((+))
        XB --> AddB
        AddB --> YB["x + F(x)"]
    end

    subgraph HC
        XH[x] --> FH["H_post^T * F(H_pre * x)"]
        FH --> AddH((+))
        XH --> HresH["H_res * x"]
        HresH --> AddH
        AddH --> YH["Can explode!"]
    end

    subgraph mHC
        XM[x] --> FM["H_post^T * F(H_pre * x)"]
        FM --> AddM((+))
        XM --> HresM["Sinkhorn(H_res) * x"]
        HresM --> AddM
        AddM --> YM["Always bounded"]
    end
```

## Mixing Matrix Modes

```mermaid
flowchart LR
    Logits["Learned Logits"]

    subgraph "softplus (HC H_res)"
        SP1["exp(logits)"]
        SP2["Positive but unbounded"]
        SP1 --> SP2
    end

    subgraph "softmax_row (H_pre, H_post)"
        SR1["softmax per row"]
        SR2["Rows sum to 1"]
        SR1 --> SR2
    end

    subgraph "doubly_stochastic (mHC H_res)"
        DS1["exp then Sinkhorn"]
        DS2["Rows AND cols sum to 1"]
        DS1 --> DS2
    end

    Logits --> SP1
    Logits --> SR1
    Logits --> DS1
```

## When to Use Each

| Variant | Use Case |
|---------|----------|
| **Baseline** | Simple tasks, shallow networks, debugging |
| **HC** | When you need expressiveness and can tune carefully |
| **mHC** | Deep networks (24+ layers), production training |

## Related Pages

- [[Architecture]] - System architecture
- [[Algorithm]] - The mHC algorithm details
- [[Results]] - Performance comparison
