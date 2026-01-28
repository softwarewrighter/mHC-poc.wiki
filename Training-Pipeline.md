# Training Pipeline

This page explains the training loop, metrics collection, and output generation.

## Pipeline Overview

```mermaid
flowchart TD
    subgraph Setup
        Config[YAML Config] --> Parse[Parse Config]
        Parse --> Seed[Set Random Seed]
        Seed --> Dataset[Create Dataset]
        Dataset --> Model[Build Model]
        Model --> Optimizer[Initialize AdamW]
    end

    subgraph Loop["Training Loop"]
        Batch[Get Batch] --> Forward[Forward Pass]
        Forward --> Loss[Compute Loss]
        Loss --> Backward[Backward Pass]
        Backward --> Update[Update Weights]
        Update --> Metrics[Collect Metrics]
        Metrics --> Log[Log to JSONL]
        Log --> Batch
    end

    subgraph Output
        JSONL[metrics.jsonl]
        Plots[Generate Plots]
        JSONL --> Plots
    end

    Setup --> Loop
    Loop --> Output
```

## Entry Points

### Full Depth Sweep

The main entry point runs all 9 configurations (3 depths x 3 variants):

```bash
bash scripts/run_depth_sweep.sh
```

```mermaid
flowchart LR
    Script[run_depth_sweep.sh]

    subgraph Configs["Generated Configs"]
        C12B[12L Baseline]
        C12H[12L HC]
        C12M[12L mHC]
        C24B[24L Baseline]
        C24H[24L HC]
        C24M[24L mHC]
        C48B[48L Baseline]
        C48H[48L HC]
        C48M[48L mHC]
    end

    subgraph Runs["Training Runs"]
        R1[Run 1]
        R2[Run 2]
        R9[Run 9]
    end

    Script --> Configs
    Configs --> Runs
```

### Single Training Run

```bash
python -m mlx.src.train --config mlx/configs/tiny_24l_mhc.yaml --out runs/my_run
```

## Training Loop

From [train.py](../blob/main/mlx/src/train.py):

```mermaid
flowchart TD
    Start[Start Training]
    GetBatch["x, y = dataset.batch()"]
    ValueGrad["loss, grads = value_and_grad(model, x, y)"]
    OptUpdate["optimizer.update(model, grads)"]
    Eval["mx.eval(loss)"]

    subgraph Metrics["Collect Metrics"]
        GradNorm["grad_global_norm(grads)"]
        NaN["has_nan_or_inf(loss, logits)"]
        Gain["gain_proxy_from_Hres(H_res)"]
    end

    WriteMetrics["Write to metrics.jsonl"]
    Print["Print progress"]
    CheckDone{Done?}
    End[End Training]
    Plot[Generate Plots]

    Start --> GetBatch
    GetBatch --> ValueGrad
    ValueGrad --> OptUpdate
    OptUpdate --> Eval
    Eval --> Metrics
    Metrics --> WriteMetrics
    WriteMetrics --> Print
    Print --> CheckDone
    CheckDone -->|No| GetBatch
    CheckDone -->|Yes| End
    End --> Plot
```

## Dataset

The synthetic "incrementing token" dataset:

```mermaid
flowchart LR
    subgraph "Sequence Generation"
        Start["Random start s"]
        Gen["Generate: s, s+1, s+2, ..., s+T"]
        Mod["Apply mod vocab_size"]
    end

    subgraph "Batch"
        Input["x = tokens[:-1]"]
        Target["y = tokens[1:]"]
    end

    Start --> Gen --> Mod --> Input
    Mod --> Target
```

Properties:
- Learnable pattern (not random noise)
- Fast to generate
- Good for stability stress testing

## Metrics

```mermaid
flowchart TD
    subgraph "Per-Step Metrics"
        Loss["loss: Cross-entropy"]
        GradNorm["grad_norm: L2 of all gradients"]
        NaN["nan_or_inf: Instability flag"]
        Gain["gain_proxy: log10 max entry of composed H_res"]
        Time["elapsed_sec: Wall clock time"]
    end

    subgraph "Output Format"
        JSONL["metrics.jsonl"]
    end

    Loss --> JSONL
    GradNorm --> JSONL
    NaN --> JSONL
    Gain --> JSONL
    Time --> JSONL
```

### Metric Details

| Metric | Purpose | Implementation |
|--------|---------|----------------|
| `loss` | Training progress | Cross-entropy on next-token prediction |
| `grad_norm` | Gradient health | L2 norm of all parameter gradients |
| `nan_or_inf` | Instability detection | Check if loss or logits contain NaN/Inf |
| `gain_proxy` | Amplification measure | log10(max(abs(prod(H_res)))) |

### Gain Proxy Calculation

```mermaid
flowchart LR
    H1["H_res layer 1"]
    H2["H_res layer 2"]
    HN["H_res layer N"]
    Prod["P = H1 * H2 * ... * HN"]
    Max["max(abs(P))"]
    Log["log10(max)"]
    Result["Gain Proxy"]

    H1 --> Prod
    H2 --> Prod
    HN --> Prod
    Prod --> Max --> Log --> Result
```

## Output Structure

```
runs/<timestamp>_<variant>_<depth>l/
├── config.json       # Copy of training config
├── metrics.jsonl     # One JSON object per step
└── plots/
    ├── loss.png          # Loss curve
    ├── grad_norm.png     # Gradient norm over time
    ├── nan_inf_events.png # Cumulative instability
    └── gain_proxy.png    # Amplification measure
```

### metrics.jsonl Format

```json
{"step": 0, "loss": 4.5, "grad_norm": 12.3, "nan_or_inf": 0, "gain_proxy_log10_max_entry": 0.1, "elapsed_sec": 0.5}
{"step": 1, "loss": 4.2, "grad_norm": 10.1, "nan_or_inf": 0, "gain_proxy_log10_max_entry": 0.2, "elapsed_sec": 1.0}
...
```

## Configuration Options

```yaml
# Model
variant: mhc              # baseline, hc, mhc
n_layers: 48              # Depth
d_model: 128              # Hidden dimension
n_heads: 4                # Attention heads
d_ff: 512                 # FFN dimension
streams: 4                # Number of parallel streams
sinkhorn_iters: 20        # Sinkhorn iterations (mHC only)

# Training
vocab_size: 256           # Vocabulary size
seq_len: 64               # Sequence length
batch_size: 32            # Batch size
steps: 500                # Training steps
lr: 0.001                 # Learning rate
weight_decay: 0.01        # AdamW weight decay

# Misc
seed: 42                  # Random seed
log_every: 10             # Print interval
```

## Plot Generation

```mermaid
flowchart TD
    JSONL[metrics.jsonl]
    Parse[Parse JSON lines]

    subgraph Plots
        Loss[loss.png]
        Grad[grad_norm.png]
        NaN[nan_inf_events.png]
        Gain[gain_proxy.png]
    end

    JSONL --> Parse
    Parse --> Loss
    Parse --> Grad
    Parse --> NaN
    Parse --> Gain
```

## Related Pages

- [[Architecture]] - System architecture
- [[Model-Variants]] - Model differences
- [[Results]] - Training results
