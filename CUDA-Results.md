# CUDA Results

Training results from the PyTorch/CUDA implementation on NVIDIA RTX 5060 Ti.

> **Platform**: NVIDIA GeForce RTX 5060 Ti (Blackwell), PyTorch 2.10.0+cu128
>
> For Apple Silicon results, see [[Results]].
> For cross-platform comparison, see [[Cross-Platform-Comparison]].

## Quick Demo Results

### Configuration

| Parameter | Value |
|-----------|-------|
| Variant | mHC |
| Layers | 24 |
| d_model | 128 |
| n_heads | 4 |
| seq_len | 64 |
| steps | 50 |

### Training Metrics

```mermaid
xychart-beta
    title "CUDA Demo: Loss Over Training"
    x-axis "Step" [0, 10, 20, 30, 40, 50]
    y-axis "Loss" 0 --> 6
    line [5.6, 3.7, 1.9, 0.7, 0.25, 0.12]
```

| Metric | Start (step 0) | End (step 49) | Change |
|--------|----------------|---------------|--------|
| Loss | 5.615 | 0.118 | -97.9% |
| Grad Norm | 0.747 | 0.106 | -85.8% |
| Gain Proxy | -0.602 | -0.602 | **0%** |
| NaN/Inf | 0 | 0 | - |
| Time | - | 17.1 sec | 2.9 steps/sec |

### Key Observations

```mermaid
flowchart LR
    subgraph "CUDA Demo Success"
        L["Loss: 5.6 -> 0.12"]
        G["Gradients: Smooth decay"]
        GP["Gain: Constant -0.602"]
        N["NaN events: Zero"]
    end
```

1. **Rapid convergence** - 97.9% loss reduction in 50 steps
2. **Smooth gradient decay** - No spikes or instability
3. **Bounded gain** - Constant at -0.602 throughout
4. **Zero instability** - No NaN/Inf events

## Full Training Run (500 steps)

### Results

| Metric | Start (step 0) | End (step 499) |
|--------|----------------|----------------|
| Loss | 5.615 | 0.00215 |
| Grad Norm | 0.747 | 0.00254 |
| Gain Proxy | -0.602 | -0.602 |
| NaN/Inf | 0 | 0 |
| Time | - | 166 sec |

### Training Curve

```mermaid
xychart-beta
    title "CUDA Full Run: Loss Convergence"
    x-axis "Step" [0, 100, 200, 300, 400, 500]
    y-axis "Loss" 0 --> 6
    line [5.6, 0.024, 0.0088, 0.0048, 0.0031, 0.0022]
```

## Standard vs SDPA Comparison

### Performance

| Config | Standard | SDPA | Speedup |
|--------|----------|------|---------|
| Demo (seq=64) | 2.89 steps/sec | 3.01 steps/sec | **+4%** |
| Long (seq=256) | 2.08 steps/sec | 2.11 steps/sec | **+1%** |

### Numerical Equivalence

| Metric | Standard | SDPA | Match |
|--------|----------|------|-------|
| Final Loss | 0.118 | 0.119 | ~Yes |
| Gain Proxy | -0.602 | -0.602 | **Exact** |
| NaN Events | 0 | 0 | Yes |

```mermaid
flowchart TD
    subgraph "SDPA Results"
        Same["Same numerical results"]
        Faster["Slightly faster (~1-4%)"]
        Native["Uses PyTorch native kernels"]
    end

    SDPA --> Same & Faster & Native
```

## Correctness Validation

### Gain Proxy Match

The critical validation metric:

| Platform | Gain Proxy (24L mHC) |
|----------|---------------------|
| MLX (Apple Silicon) | **-0.6** |
| CUDA Standard | **-0.602** |
| CUDA SDPA | **-0.602** |

```mermaid
flowchart LR
    subgraph "Validation"
        MLX["MLX: -0.6"]
        CUDA["CUDA: -0.602"]
        SDPA["SDPA: -0.602"]
    end

    MLX --> |"Match"| Valid["Algorithm Validated"]
    CUDA --> |"Match"| Valid
    SDPA --> |"Match"| Valid
```

**Conclusion**: Identical gain proxy values confirm the Sinkhorn-Knopp doubly-stochastic projection is correctly implemented.

## Reproducibility

### Commands

```bash
# Quick demo
source cuda/.venv/bin/activate
python -m cuda.src.train --config cuda/configs/demo_mhc.yaml --out runs/cuda_demo

# Full run
python -m cuda.src.train --config cuda/configs/tiny_24l_mhc.yaml --out runs/cuda_full

# SDPA demo
python -m cuda.src.train_sdpa --config cuda/configs/demo_mhc_sdpa.yaml --out runs/cuda_sdpa

# Full depth sweep
bash scripts/run_cuda_depth_sweep.sh
```

### Output Structure

```
runs/cuda_demo/
├── config.json      # Training configuration
└── metrics.jsonl    # Per-step metrics
```

### Metrics Format

```json
{
  "step": 49,
  "loss": 0.118,
  "grad_norm": 0.106,
  "nan_or_inf": 0,
  "nan_or_inf_total": 0,
  "gain_proxy_log10_max_entry": -0.602,
  "elapsed_sec": 17.1
}
```

## Analysis Summary

```mermaid
flowchart TD
    subgraph "CUDA Implementation Status"
        Complete["Implementation: Complete"]
        Validated["Correctness: Validated"]
        Performance["Performance: Comparable"]
    end

    subgraph "Key Findings"
        GainMatch["Gain proxy matches MLX exactly"]
        Converges["Model converges correctly"]
        SDPAWorks["SDPA provides modest speedup"]
    end

    Complete --> GainMatch
    Validated --> Converges
    Performance --> SDPAWorks
```

## Related Pages

- [[Results]] - Apple Silicon (MLX) results
- [[Cross-Platform-Comparison]] - Detailed Apple vs CUDA analysis
- [[Flash-Attention-Analysis]] - SDPA and GPU compatibility
- [[CUDA-Implementation]] - Implementation details
