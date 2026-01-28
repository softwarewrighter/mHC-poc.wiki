# Architecture

This page explains the system architecture of the mHC-POC repository.

## High-Level Overview

```mermaid
flowchart TB
    subgraph Input
        Config[YAML Config]
        Dataset[Synthetic Dataset]
    end

    subgraph Models
        Baseline[TinyLM Baseline]
        HC[TinyLM HC]
        mHC[TinyLM mHC]
    end

    subgraph Core
        Train[train.py]
        Metrics[metrics.py]
        Plot[plot.py]
    end

    subgraph Output
        JSONL[metrics.jsonl]
        Plots[PNG Plots]
    end

    Config --> Train
    Dataset --> Train
    Train --> Baseline
    Train --> HC
    Train --> mHC
    Baseline --> Metrics
    HC --> Metrics
    mHC --> Metrics
    Metrics --> JSONL
    JSONL --> Plot
    Plot --> Plots
```

## Module Dependencies

```mermaid
flowchart TD
    train[train.py] --> model_baseline[model_baseline.py]
    train --> model_hc[model_hc.py]
    train --> model_mhc[model_mhc.py]
    train --> dataset[dataset.py]
    train --> metrics[metrics.py]
    train --> plot[plot.py]

    model_hc --> mhc[mhc.py]
    model_mhc --> mhc

    model_baseline --> transformer_block[transformer_block.py]
    model_hc --> transformer_block
    model_mhc --> transformer_block
```

## Component Details

### Core Algorithm ([mhc.py](../blob/main/mlx/src/mhc.py))

The heart of the implementation:

| Component | Purpose |
|-----------|---------|
| `sinkhorn_doubly_stochastic()` | Projects matrix to doubly-stochastic |
| `StreamMix` | Learned SxS mixing matrix with constraint modes |
| `apply_stream_mix()` | Applies mixing to stream representations |

### Model Variants

All variants share identical components except the residual path:

```mermaid
flowchart LR
    subgraph Shared["Shared Components"]
        Embed[Embedding]
        Pos[Positional]
        Attn[Attention]
        MLP[MLP]
        LN[LayerNorm]
        Head[Output Head]
    end

    subgraph Residual["Residual Path - DIFFERS"]
        B[Baseline: x + F]
        H[HC: H_res * x + F]
        M[mHC: Sinkhorn H_res * x + F]
    end
```

### Transformer Block ([transformer_block.py](../blob/main/mlx/src/transformer_block.py))

Standard pre-norm Transformer block:

```mermaid
flowchart TD
    Input[Input x] --> LN1[LayerNorm]
    LN1 --> Attn[Multi-Head Attention]
    Attn --> Add1[Add]
    Input --> Add1
    Add1 --> LN2[LayerNorm]
    LN2 --> FF[Feed-Forward]
    FF --> Add2[Add]
    Add1 --> Add2
    Add2 --> Output[Output]
```

## Data Flow Through Models

### Baseline Model

```mermaid
flowchart LR
    Tokens[Tokens B,T] --> Embed[Embed + Pos]
    Embed --> Block1[Block 1]
    Block1 --> Block2[Block 2]
    Block2 --> BlockN[Block N]
    BlockN --> LN[LayerNorm]
    LN --> Head[Linear Head]
    Head --> Logits[Logits B,T,V]
```

### HC/mHC Model

```mermaid
flowchart TD
    Tokens[Tokens B,T] --> Embed[Embed + Pos]
    Embed --> Tile["Tile to S streams B,T,S,D"]

    subgraph Layer["Per Layer"]
        direction TB
        X[x] --> HPre["H_pre mix"]
        HPre --> Merge["Mean merge to B,T,D"]
        Merge --> Block[Transformer Block]
        Block --> Broadcast["Broadcast to S streams"]
        Broadcast --> HPost["H_post^T mix"]

        X --> HRes["H_res mix"]
        HRes --> Add[Add]
        HPost --> Add
        Add --> XNext[x_next]
    end

    Tile --> Layer
    Layer --> Mean["Mean across streams"]
    Mean --> LN[LayerNorm]
    LN --> Head[Linear Head]
    Head --> Logits[Logits B,T,V]
```

## Configuration

Configs are YAML files in [mlx/configs/](../tree/main/mlx/configs):

```yaml
variant: mhc          # baseline, hc, or mhc
n_layers: 48          # depth
d_model: 128          # hidden dimension
n_heads: 4            # attention heads
streams: 4            # number of parallel streams
sinkhorn_iters: 20    # Sinkhorn iterations for mHC
```

## Output Structure

Each training run produces:

```
runs/<timestamp>_<variant>_<depth>l/
├── config.json       # Training configuration
├── metrics.jsonl     # One JSON per step
└── plots/
    ├── loss.png
    ├── grad_norm.png
    ├── nan_inf_events.png
    └── gain_proxy.png
```

## Related Pages

- [[Algorithm]] - Detailed algorithm explanation
- [[Model-Variants]] - Comparison of model variants
- [[Training-Pipeline]] - Training loop details
