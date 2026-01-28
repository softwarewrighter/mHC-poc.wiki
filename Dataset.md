# Dataset

This page explains the synthetic dataset used for stability stress testing.

## Overview

The project uses an **Incrementing Token Dataset** - a synthetic sequence where each token is one more than the previous (modulo vocab size).

```mermaid
flowchart LR
    Start["Random start s"]
    Gen["s, s+1, s+2, ..., s+T"]
    Mod["mod vocab_size"]
    Split["Split into input/target"]

    Start --> Gen --> Mod --> Split
```

## How It Works

```
Start with random token s (0 to vocab_size-1)
Generate sequence: s, s+1, s+2, ..., s+seq_len
Apply modulo: each token mod vocab_size
Task: predict next token
```

### Example

With `vocab_size=256` and `seq_len=8`:

```
Random start: 42

Full sequence: [42, 43, 44, 45, 46, 47, 48, 49, 50]

Input (x):  [42, 43, 44, 45, 46, 47, 48, 49]
Target (y): [43, 44, 45, 46, 47, 48, 49, 50]
```

### Wraparound Example

With start near vocab boundary:

```
Random start: 253

Full sequence: [253, 254, 255, 0, 1, 2, 3, 4, 5]
                          ↑ wraps around

Input (x):  [253, 254, 255, 0, 1, 2, 3, 4]
Target (y): [254, 255, 0, 1, 2, 3, 4, 5]
```

## Implementation

From [dataset.py](../blob/main/mlx/src/dataset.py):

```python
class IncrementingTokenDataset:
    def batch(self, batch_size):
        starts = random.randint(0, vocab_size, shape=(batch_size, 1))
        idx = arange(seq_len + 1)
        seq = (starts + idx) % vocab_size
        x = seq[:, :-1]  # Input
        y = seq[:, 1:]   # Target
        return x, y
```

## Why This Dataset?

```mermaid
flowchart TD
    subgraph "Design Goals"
        G1["Test stability, not capability"]
        G2["Fast iteration"]
        G3["Clear success metric"]
    end

    subgraph "Dataset Properties"
        P1["Learnable pattern"]
        P2["No I/O overhead"]
        P3["Perfect = loss near 0"]
    end

    G1 --> P1
    G2 --> P2
    G3 --> P3
```

| Property | Why It Matters |
|----------|----------------|
| **Learnable** | Unlike random noise, the model can actually learn this pattern |
| **Trivially simple** | A working model should achieve near-zero loss |
| **Fast to generate** | No disk I/O, no tokenization, no preprocessing |
| **Deterministic** | Ground truth is always `(current_token + 1) % vocab` |
| **Synthetic** | No licensing, privacy, or data quality concerns |

## What Success Looks Like

For a stable, working model:

| Metric | Expected Value |
|--------|----------------|
| Final loss | Near 0 (e.g., 0.0002) |
| Gradient norm | Bounded, decreasing |
| NaN events | Zero |

## What This Dataset Does NOT Test

This dataset intentionally avoids testing:

- Real language understanding
- Generalization to unseen patterns
- Long-range dependencies
- Semantic knowledge

These would require real text data and longer training - not the goal here.

## Problem Domain

**Task:** Next-token prediction (autoregressive language modeling)

```mermaid
flowchart LR
    Input["Input: token sequence"]
    Model["Model: TinyLM"]
    Output["Output: next token probabilities"]
    Loss["Loss: cross-entropy vs target"]

    Input --> Model --> Output --> Loss
```

This is the same objective used by GPT, LLaMA, and other language models - just on a trivial synthetic pattern instead of natural language.

## Configuration

From YAML configs:

```yaml
vocab_size: 256    # Token vocabulary size
seq_len: 64        # Sequence length
batch_size: 32     # Samples per batch
```

## Related Pages

- [[Training-Pipeline]] - How training uses this dataset
- [[Results]] - What the experiments show
- [[Model-Variants]] - The models being tested
