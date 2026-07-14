# GPT From Scratch

A decoder-only transformer trained on Tiny Shakespeare — 10.79 million parameters, built cell by cell from the mathematical primitives. Not a wrapper around a framework's transformer block. The attention mechanism, positional encoding, multi-head self-attention, and causal masking are all implemented from first principles and derived before being written.

---

## Architecture

```
Input (character sequence, up to 256 chars)
    |
  Token Embedding (65 vocab × 384 channels)
  + Positional Embedding (256 positions × 384 channels)
    |
  6× Transformer Blocks:
      LayerNorm
      → MultiHead Self-Attention (6 heads × 64 head_size, causal mask)
      → Residual connection
      LayerNorm
      → FeedForward (384 → 1536 → 384, ReLU)
      → Residual connection
    |
  LayerNorm
    |
  Linear(384, 65) → logits
    |
  Output (next character distribution)
```

**10,788,929 parameters**

---

## Training

| Step | Train Loss | Val Loss |
|------|-----------|---------|
| 0 | 4.2846 | 4.2820 |
| 500 | 1.8844 | 1.9992 |
| 1000 | 1.5328 | 1.7195 |
| 2000 | 1.3061 | 1.5518 |
| 3500 | 1.1592 | 1.4893 |
| 5000 | **1.0505** | **1.4971** |

Training time: **49.8 minutes** on Apple M-series MPS.
Dataset: 1,115,394 characters from Tiny Shakespeare.

---

## Generated Output

After 5,000 steps on Tiny Shakespeare:

```
ESIO:
Telcome, how his my love.

BAPTISTES:
Play you, look to encounter Henry, say yoursel: and you had?

HASTINGS:
I come.

QUEEN MARGARET:
O, what is destrembland croop'd in two join?
Which
```

Character-by-character generation that has learned speaker labels, line structure, iambic rhythm approximations, and early-modern English vocabulary patterns — from nothing but next-character prediction.

---

## What Was Built From Scratch

**The derivation path, not just the implementation:**

1. **Attention as weighted averaging** — implemented first as an explicit loop, then as matrix multiplication with a lower-triangular mask, then the full query/key/value formulation
2. **Scaled dot-product attention** — `wei = q @ k.T / sqrt(head_size)`, derived the reason for the scaling (unit variance preservation before softmax)
3. **Causal masking** — `tril` mask that prevents any position from attending to future positions; this is what makes it an autoregressive model
4. **Multi-head attention** — multiple attention heads in parallel, each with its own Q/K/V projections, concatenated and projected back
5. **Positional embeddings** — learned, not sinusoidal; the model has no notion of position otherwise
6. **Residual connections + LayerNorm** — essential for training stability at 6 layers deep; gradient flows through the residual path directly

---

## Hyperparameters

| Parameter | Value | Reason |
|-----------|-------|--------|
| `n_embd` | 384 | Embedding dimension — balances capacity vs training time |
| `n_head` | 6 | 6 × 64 = 384; heads divide evenly |
| `n_layer` | 6 | Enough depth for non-trivial pattern composition |
| `block_size` | 256 | Context window; 256 chars is sufficient for sentence-level coherence |
| `dropout` | 0.2 | Regularisation; the dataset is small (1.1M chars) relative to parameter count |
| `learning_rate` | 3e-4 | Standard Adam starting point for transformers at this scale |
| `batch_size` | 64 | Fills MPS memory comfortably while giving stable gradient estimates |

---

## Design Decisions

**Character-level, not word-level.** No pretrained tokenizer. The vocabulary is the 65 distinct characters in Shakespeare — lowercase, uppercase, punctuation, newlines. This keeps the tokenizer trivially simple and forces the model to learn subword structure entirely from patterns in the data.

**Bigram baseline before the full model.** A bigram model (embedding table only, no attention) was implemented first as a sanity check. It generates noise. The gap between bigram and GPT output is the measurable contribution of the attention mechanism.

**Learned positional embeddings over sinusoidal.** The original "Attention Is All You Need" used sinusoidal; GPT-style models learn them. Both work. Learned embeddings add ~100k parameters but adapt to the specific positional statistics of the training data.

**Pre-norm (LayerNorm before attention) over post-norm.** More stable training for deeper stacks. The original transformer used post-norm; modern practice moved to pre-norm after observing easier optimisation.

---

## Project Structure

```
gpt_from_scratch/
    tiny_gpt.ipynb          # Full derivation: bigram → attention → GPT
    gpt_shakespeare.pth     # Trained model weights (10.79M params)
    input.txt               # Tiny Shakespeare corpus (1.1M chars)
    README.md
```

---

## Usage

**Generate text:**

```python
checkpoint = torch.load('gpt_shakespeare.pth')
model = GPTLanguageModel().to(device)
model.load_state_dict(checkpoint)
model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
output = model.generate(context, max_new_tokens=500)
print(decode(output[0].tolist()))
```

---

## Dependencies

- Python 3.x
- PyTorch (MPS acceleration on Apple Silicon)
- numpy, matplotlib

---

## What This Demonstrates

- Complete transformer decoder from mathematical first principles
- Derivation of scaled dot-product attention — why each component exists
- Multi-head attention as parallel feature extraction across different representation subspaces
- Causal masking and autoregressive generation
- Residual connections and pre-LayerNorm for deep network stability
- The gap between a statistical baseline (bigram) and a learned sequence model (attention)

---

*Part of a series building ML models from the ground up. Each project adds complexity while keeping the engineering fundamentals tight.*
