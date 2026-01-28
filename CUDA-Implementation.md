# CUDA Implementation

This page documents the PyTorch/CUDA implementation of mHC, which mirrors the MLX (Apple Silicon) implementation for cross-platform validation.

## Overview

```mermaid
flowchart LR
    subgraph "Phase 1: Apple Silicon"
        MLX[MLX Implementation]
        Apple[M-series GPU]
    end

    subgraph "Phase 2: CUDA"
        PyTorch[PyTorch Implementation]
        NVIDIA[NVIDIA GPU]
    end

    MLX --> |"Port & Validate"| PyTorch
```

The CUDA implementation provides:
- **Correctness validation** - Same algorithm, different framework
- **Performance comparison** - Apple Silicon vs NVIDIA
- **SDPA support** - Flash attention via PyTorch's native SDPA

## Hardware Tested

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA GeForce RTX 5060 Ti (Blackwell) |
| CUDA | 13.0 (system) / 12.8 (PyTorch) |
| PyTorch | 2.10.0+cu128 |
| Python | 3.12.8 |

## Architecture

### Standard Attention Pipeline

```mermaid
flowchart TD
    subgraph "train.py"
        Config[Load Config] --> Model[Build Model]
        Model --> Train[Training Loop]
        Train --> Metrics[Save Metrics]
    end

    subgraph "Models"
        Baseline[model_baseline.py]
        HC[model_hc.py]
        mHC[model_mhc.py]
    end

    subgraph "Core"
        TB[transformer_block.py]
        MHC[mhc.py]
    end

    Model --> Baseline & HC & mHC
    Baseline & HC & mHC --> TB
    HC & mHC --> MHC
```

### SDPA Attention Pipeline

```mermaid
flowchart TD
    subgraph "train_sdpa.py"
        Config2[Load Config] --> Model2[Build SDPA Model]
        Model2 --> Train2[Training Loop]
        Train2 --> Metrics2[Save Metrics]
    end

    subgraph "SDPA Models"
        BaselineS[model_baseline_sdpa.py]
        HCS[model_hc_sdpa.py]
        mHCS[model_mhc_sdpa.py]
    end

    subgraph "SDPA Core"
        TBS[transformer_block_sdpa.py]
        MHC2[mhc.py]
    end

    Model2 --> BaselineS & HCS & mHCS
    BaselineS & HCS & mHCS --> TBS
    HCS & mHCS --> MHC2
```

## File Structure

```
cuda/
├── README.md
├── requirements.txt
├── docs/
│   ├── results.md           # CUDA-specific results
│   └── comparisons.md       # Cross-platform benchmarks
├── configs/
│   ├── demo_mhc.yaml        # Standard attention demo
│   ├── demo_mhc_sdpa.yaml   # SDPA attention demo
│   └── tiny_*_*.yaml        # Depth sweep configs
└── src/
    ├── mhc.py                     # Core Sinkhorn-Knopp (shared)
    ├── transformer_block.py       # Standard nn.MultiheadAttention
    ├── transformer_block_sdpa.py  # PyTorch SDPA
    ├── model_baseline.py          # Standard baseline
    ├── model_baseline_sdpa.py     # SDPA baseline
    ├── model_hc.py                # Standard HC
    ├── model_hc_sdpa.py           # SDPA HC
    ├── model_mhc.py               # Standard mHC
    ├── model_mhc_sdpa.py          # SDPA mHC
    ├── train.py                   # Standard training
    └── train_sdpa.py              # SDPA training
```

## Attention Backends

### Standard (`nn.MultiheadAttention`)

Uses PyTorch's built-in multi-head attention:

```python
self.attn = nn.MultiheadAttention(
    d_model, n_heads, dropout=dropout, batch_first=True
)
```

**Pros:** Universal compatibility
**Cons:** May not use optimal kernels

### SDPA (`F.scaled_dot_product_attention`)

Uses PyTorch 2.0+'s Scaled Dot-Product Attention:

```python
attn_out = F.scaled_dot_product_attention(
    q, k, v, dropout_p=dropout_p, is_causal=True
)
```

**Backend selection** (automatic):
1. **Flash Attention** - Ampere+ GPUs, O(N) memory
2. **Memory-Efficient** - Fallback for larger sequences
3. **Math** - Fallback for older GPUs

## Quick Start

### Setup
```bash
cd cuda
uv venv
source .venv/bin/activate
uv pip install -r cuda/requirements.txt
```

### Verify CUDA
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Run Demo
```bash
# Standard attention
python -m cuda.src.train --config cuda/configs/demo_mhc.yaml --out runs/cuda_demo

# SDPA attention
python -m cuda.src.train_sdpa --config cuda/configs/demo_mhc_sdpa.yaml --out runs/cuda_sdpa
```

### Run Full Depth Sweep
```bash
bash scripts/run_cuda_depth_sweep.sh
```

## Implementation Notes

### Tensor Contiguity Fix

The original implementation used `.view()` which fails on non-contiguous tensors:

```python
# Original (fails)
loss = loss_fn(logits.view(B * T, V), y.view(B * T))

# Fixed
loss = loss_fn(logits.reshape(B * T, V), y.reshape(B * T))
```

### Sinkhorn-Knopp Implementation

The core algorithm is identical to MLX:

```python
def sinkhorn_doubly_stochastic(A, iters=20, eps=1e-12):
    X = A
    for _ in range(iters):
        X = X / torch.clamp(X.sum(dim=1, keepdim=True), min=eps)
        X = X / torch.clamp(X.sum(dim=0, keepdim=True), min=eps)
    return X
```

## Related Pages

- [[CUDA-Results]] - Training results and metrics
- [[Cross-Platform-Comparison]] - Apple Silicon vs CUDA
- [[Flash-Attention-Analysis]] - SDPA and compatibility issues
- [[Algorithm]] - Core mHC algorithm details
