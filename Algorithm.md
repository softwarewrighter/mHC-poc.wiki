# Algorithm

This page explains the mHC algorithm and the Sinkhorn-Knopp projection.

## The Core Problem

In deep networks, residual connections allow signals to flow through many layers. When using multi-stream residuals (Hyper-Connections), the mixing matrices can amplify signals:

```mermaid
flowchart LR
    subgraph "Layer 1"
        X1[x] --> H1["H_res (gain 1.1x)"]
        H1 --> Y1["1.1x signal"]
    end

    subgraph "Layer 10"
        X10[x] --> H10["H_res (gain 1.1x)"]
        H10 --> Y10["2.6x signal"]
    end

    subgraph "Layer 48"
        X48[x] --> H48["H_res (gain 1.1x)"]
        H48 --> Y48["97x signal EXPLOSION"]
    end

    Y1 -.-> X10
    Y10 -.-> X48
```

Even a 10% gain per layer compounds: `1.1^48 = 97x` amplification.

## The mHC Solution

mHC constrains `H_res` to be **doubly stochastic**, guaranteeing:
- All eigenvalues have magnitude at most 1
- No signal amplification across depth
- Stable training at any depth

## Doubly Stochastic Matrices

A matrix is doubly stochastic when:
1. All entries are non-negative
2. Each row sums to 1
3. Each column sums to 1

Example (4x4):

```
| 0.25 | 0.25 | 0.25 | 0.25 |  = 1.0
| 0.25 | 0.25 | 0.25 | 0.25 |  = 1.0
| 0.25 | 0.25 | 0.25 | 0.25 |  = 1.0
| 0.25 | 0.25 | 0.25 | 0.25 |  = 1.0
  ----   ----   ----   ----
  1.0    1.0    1.0    1.0
```

## The Sinkhorn-Knopp Algorithm

The [Sinkhorn-Knopp algorithm](https://msp.org/pjm/1967/21-2/p14.xhtml) (1967) projects any positive matrix to doubly-stochastic through alternating row and column normalization:

```mermaid
flowchart TD
    Logits["Learned logits (unconstrained)"]
    Exp["exp(logits) = A"]

    subgraph Iterate["Repeat K times"]
        direction TB
        RowNorm["A = A / row_sums"]
        ColNorm["A = A / col_sums"]
        RowNorm --> ColNorm
        ColNorm --> RowNorm
    end

    Result["Doubly stochastic H_res"]

    Logits --> Exp
    Exp --> Iterate
    Iterate --> Result
```

### Step-by-Step Example

Starting matrix (after exp):
```
| 2.0 | 1.0 | 1.0 |
| 1.0 | 2.0 | 1.0 |
| 1.0 | 1.0 | 3.0 |
```

**Iteration 1 - Row normalize:**
```
| 0.50 | 0.25 | 0.25 |  (sum = 4, divide by 4)
| 0.25 | 0.50 | 0.25 |  (sum = 4, divide by 4)
| 0.20 | 0.20 | 0.60 |  (sum = 5, divide by 5)
  ----   ----   ----
  0.95   0.95   1.10    (columns not equal yet)
```

**Iteration 1 - Column normalize:**
```
| 0.53 | 0.26 | 0.23 |
| 0.26 | 0.53 | 0.23 |
| 0.21 | 0.21 | 0.55 |
  ----   ----   ----
  1.00   1.00   1.00    (columns now sum to 1)
```

After K=20 iterations, converges to doubly stochastic.

## Implementation

From [mhc.py](../blob/main/mlx/src/mhc.py):

```python
def sinkhorn_doubly_stochastic(A, iters=20, eps=1e-12):
    X = A
    for _ in range(iters):
        # Row normalize
        row_sum = sum(X, axis=1, keepdims=True)
        X = X / max(row_sum, eps)
        # Col normalize
        col_sum = sum(X, axis=0, keepdims=True)
        X = X / max(col_sum, eps)
    return X
```

## StreamMix Modes

The `StreamMix` class supports three constraint modes:

```mermaid
flowchart TD
    Logits[Learned Logits]

    subgraph Modes
        SP["softplus: exp(logits) - unconstrained positive"]
        SR["softmax_row: row-stochastic only"]
        DS["doubly_stochastic: Sinkhorn projection"]
    end

    Logits --> SP
    Logits --> SR
    Logits --> DS

    SP --> HC["Used in HC H_res"]
    SR --> Pre["Used in H_pre, H_post"]
    DS --> mHC["Used in mHC H_res"]
```

| Mode | Constraint | Used For |
|------|-----------|----------|
| `softplus` | Non-negative only | HC residual (can amplify) |
| `softmax_row` | Rows sum to 1 | Pre/post mixing |
| `doubly_stochastic` | Rows AND cols sum to 1 | mHC residual (bounded) |

## The Update Equation

At layer `l`, the multi-stream update is:

```
x_{l+1} = H_res(l) * x_l + H_post(l)^T * F(H_pre(l) * x_l)
```

```mermaid
flowchart LR
    X["x_l [B,T,S,D]"]

    X --> HPre["H_pre mix"]
    HPre --> Merge["Mean merge"]
    Merge --> F["Transformer F"]
    F --> Broadcast["Broadcast to S"]
    Broadcast --> HPost["H_post^T mix"]
    HPost --> Add((+))

    X --> HRes["H_res mix"]
    HRes --> Add
    Add --> XNext["x_{l+1}"]
```

Where:
- `H_pre`: Mixes streams before the transformer block
- `H_post^T`: Distributes output back to streams
- `H_res`: Residual mixing (doubly stochastic in mHC)
- `F`: Standard transformer block (attention + MLP)

## Why It Works

### Mathematical Guarantee

For doubly stochastic matrices:
1. All eigenvalues satisfy |lambda| <= 1
2. Product of doubly stochastic matrices is doubly stochastic
3. Therefore: `H_res^(L)` stays bounded as L increases

### Intuition: Fair Mixing

Think of streams as water pipes:
- Each pipe sends out exactly what it receives
- Total water is conserved
- No pipe can accumulate or deplete
- System stays balanced at any depth

## Gain Proxy Metric

The codebase measures amplification using a "gain proxy":

```python
def gain_proxy_from_Hres(Hres_list):
    P = Hres_list[0]
    for H in Hres_list[1:]:
        P = matmul(H, P)  # Compose all H_res
    return log10(max(abs(P)))
```

- **HC at 48 layers**: gain ~27 (10^27 amplification)
- **mHC at 48 layers**: gain ~-0.6 (bounded)

## References

1. Sinkhorn, R., & Knopp, P. (1967). [Concerning nonnegative matrices and doubly stochastic matrices](https://msp.org/pjm/1967/21-2/p14.xhtml). Pacific Journal of Mathematics, 21(2), 343-348.
2. Manifold-Constrained Hyper-Connections. [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)

## Related Pages

- [[History]] - Evolution from ResNet to mHC
- [[Architecture]] - System architecture
- [[Model-Variants]] - How variants differ
- [[Results]] - Experimental results
