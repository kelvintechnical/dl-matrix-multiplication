# Lab 03: Matrix Multiplication — The Operation at the Heart of Deep Learning

**Series:** `dl-foundations-math` · **Lab 3 of the Novice → Expert path**
**Subjects covered:** dot product, matrix multiply, batched matmul, einsum, transpose, identity matrix, dense layer math, attention preview
**Career arcs covered:** ML Engineer (every layer is a matmul), AI Engineer (attention is matmul), Kaggle (dense layers), Research (linear algebra fluency), Interview (shape narration)
**Prerequisite:** [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes), [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations)
**Time Estimate:** 45–60 minutes
**Difficulty arc:** Tasks 1–6 foundation · 7–12 practical · 13–17 advanced · 18–20 interview-realistic

---

## 🎯 Objective

Master matrix multiplication so thoroughly that you can predict any layer's output shape, recognize when transposes are needed, and read attention equations confidently. By the end of this lab you can derive `nn.Linear`, batched attention, and einsum patterns from first principles.

---

## 🧠 Concept: Matmul Is Patterned Dot Products

A matrix multiplication is a **grid of dot products**.

```
    A (M,K)              B (K,N)             C (M,N)
  [ a11 a12 ]         [ b11 b12 b13 ]     [ c11 c12 c13 ]
  [ a21 a22 ]    @    [ b21 b22 b23 ]  =  [ c21 c22 c23 ]
  [ a31 a32 ]                              [ c31 c32 c33 ]

Each cell c_ij in C is:
  c_ij = sum over k of A[i, k] * B[k, j]

The "K" dimension is what cancels.
The "M" rows of A and the "N" columns of B survive.
```

> **The matmul law:** `(M, K) @ (K, N) → (M, N)`. Inner dims must match. They cancel. Outer dims survive.

---

## 📚 Matmul Reference Table

| Form | Operator | Shape rule |
|---|---|---|
| Dot product | `a @ b` (both 1D) | `(K,) @ (K,) → scalar` |
| Matrix × vector | `M @ v` | `(M, K) @ (K,) → (M,)` |
| Matrix × matrix | `A @ B` | `(M, K) @ (K, N) → (M, N)` |
| Batched matmul | `A @ B` (3D+) | `(B, M, K) @ (B, K, N) → (B, M, N)` |
| Transpose | `A.T` or `A.transpose(0, 1)` | swap last two dims |
| Identity | `torch.eye(N)` | NxN diagonal of 1s |
| General reshape matmul | `torch.einsum("ij,jk->ik", A, B)` | explicit |

> **Read shapes like a sentence:** *"(32, 784) at (784, 10) gives (32, 10)."* The 784s touch and cancel.

---

## 🛣️ Career Pathway Sidebar

| Level | Why this lab matters |
|---|---|
| Self-taught | `nn.Linear` is just `A @ B + bias` |
| Kaggle | Every classifier head is a matmul |
| ML Engineer interview | "What shape comes out of this layer?" is asked 100% of the time |
| AI Engineer (LLM) | Attention is `Q @ K^T / sqrt(d_k)`, then `@ V` |
| Research | Reading equations in papers means reading matmul patterns |

---

## 🔧 The 20 Tasks

> Each task has the standard four blocks (**Purpose / code / Expected output / Switches / Output decoded / Troubleshoot**) **plus** an **In plain English** narration with an analogy — so you understand *why* the code does what it does, not just what to type.

---

### Task 1 — The dot product (1D × 1D)

**Purpose:** Start with the simplest matmul: a single number coming out.

```python
import torch
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print("a @ b:", a @ b)
print("sum :", (a * b).sum())
```

**In plain English:**
> "Multiply two length-3 vectors with `@`. Get one number back. Confirm it equals `(a * b).sum()`."

**Analogy:** Like a fingerprint match score. You compare each feature position-by-position, multiply, then sum into one number — the overall similarity. `1×4 + 2×5 + 3×6 = 32`.

**What we're proving:** Dot product = `(a * b).sum()`. It's the simplest matmul — and it's the *only* op that produces a scalar from two vectors.

**Expected output:**

```
a @ b: tensor(32.)
sum : tensor(32.)
```

**Switches**

| Token | Meaning |
|---|---|
| `a @ b` (1D) | Dot product, returns scalar |
| `(a * b).sum()` | Equivalent expansion |

**Output decoded**

| Line | Meaning |
|---|---|
| `32` | `1*4 + 2*5 + 3*6` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Got a vector instead | One of them was 2D; check `.ndim` |

---

### Task 2 — Matrix times vector

**Purpose:** This is what `nn.Linear` does to a single sample.

```python
import torch
A = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
v = torch.tensor([1.0, 1.0, 1.0])

print("A @ v:", A @ v)
print("shape:", (A @ v).shape)
```

**In plain English:**
> "Multiply a `(2, 3)` matrix by a `(3,)` vector. Output is `(2,)` — one dot product per row of A."

**Analogy:** The matrix is a stack of "transformation recipes" — one per row. The vector is the ingredient list. Each row of the matrix produces one output number by dotting itself with the input.

**What we're proving:** `(M, K) @ (K,) → (M,)`. This is exactly what `nn.Linear` does to one sample (we'll wire batches in Task 8).

**Expected output:**

```
A @ v: tensor([ 6., 15.])
shape: torch.Size([2])
```

**Switches**

| Token | Meaning |
|---|---|
| `A @ v` | `(M, K) @ (K,) → (M,)` |

**Output decoded**

| Line | Meaning |
|---|---|
| `[6, 15]` | Row 0 dotted with `v`, row 1 dotted with `v` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape mismatch | Check that `len(v)` equals `A.shape[1]` |

---

### Task 3 — Matrix times matrix

**Purpose:** The canonical case.

```python
import torch
A = torch.tensor([[1, 2],
                  [3, 4],
                  [5, 6]], dtype=torch.float32)
B = torch.tensor([[10, 20, 30, 40],
                  [50, 60, 70, 80]], dtype=torch.float32)

C = A @ B
print("A:", A.shape, "B:", B.shape, "C:", C.shape)
print(C)
```

**In plain English:**
> "Multiply `(3, 2)` by `(2, 4)`. The two 2s in the middle are the **inner dims** — they touch and disappear. The 3 and the 4 are the **outer dims** — they survive into the result `(3, 4)`."

**Analogy:** A relay race. The inner dim is the baton being passed; both runners must hand off the same-sized baton. The outer dims are the start line (`M`) and finish line (`N`). If the batons don't match, the race fails before the runner takes a step.

**What we're proving:** `(M, K) @ (K, N) → (M, N)`. The K's cancel. Practice this until you can do it in your head — every layer in every neural network depends on it.

**Expected output:**

```
A: torch.Size([3, 2]) B: torch.Size([2, 4]) C: torch.Size([3, 4])
tensor([[110., 140., 170., 200.],
        [230., 300., 370., 440.],
        [350., 460., 570., 680.]])
```

**Switches**

| Token | Meaning |
|---|---|
| `A @ B` | `(M, K) @ (K, N) → (M, N)` |
| `dtype=torch.float32` | Force float type for safety |

**Output decoded**

| Line | Meaning |
|---|---|
| `(3,2) @ (2,4) → (3,4)` | Inner 2s cancel |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied` | Inner dims do not match; transpose one |

---

### Task 4 — Identity matrix sanity check

**Purpose:** Confirm `A @ I = A`.

```python
import torch
A = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0]])
I = torch.eye(2)
print(A @ I)
```

**In plain English:**
> "Build a `(2, 2)` matrix `A`. Multiply by `I = torch.eye(2)`. Get `A` back, unchanged."

**Analogy:** Like multiplying any number by `1`. The identity matrix is the matrix version of "one" — multiplying by it changes nothing. It's the matmul "do nothing" button.

**What we're proving:** `A @ I = A`. Useful for sanity-checking custom matmul implementations, building initial weights, and constructing residual identity branches in deep networks.

**Expected output:**

```
tensor([[1., 2.],
        [3., 4.]])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.eye(N)` | `N×N` identity matrix |

**Output decoded**

| Line | Meaning |
|---|---|
| Original `A` returned | Identity is the multiplicative neutral |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Off shape | Identity needs both dims equal to A's column count |

---

### Task 5 — Transpose

**Purpose:** The most common fix for inner-dim mismatch.

```python
import torch
A = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
print("A:", A.shape)
print("A.T:", A.T.shape)

print("A @ A.T shape:", (A @ A.T).shape)
print("A.T @ A shape:", (A.T @ A).shape)
```

**In plain English:**
> "Transpose a `(2, 3)` matrix to get `(3, 2)`. Rows become columns. `A @ A.T` gives `(2, 2)`; `A.T @ A` gives `(3, 3)`."

**Analogy:** Flipping a spreadsheet across its diagonal. Headers that used to run across the top now run down the side. The data is the same; the indexing is swapped.

**What we're proving:** `.T` is the universal fix for inner-dim mismatch. `A @ A.T` and `A.T @ A` both produce symmetric square matrices ("Gram-like"), which show up in covariance, PCA, and attention.

**Expected output:**

```
A: torch.Size([2, 3])
A.T: torch.Size([3, 2])
A @ A.T shape: torch.Size([2, 2])
A.T @ A shape: torch.Size([3, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `A.T` | Transpose, swap rows and columns |
| `A.transpose(0, 1)` | Same with explicit dims |

**Output decoded**

| Line | Meaning |
|---|---|
| `A @ A.T = (2, 2)` | Gram-like product |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `.T` does not work on 3D | Use `.transpose(dim0, dim1)` (Task 13) |

---

### Task 6 — Batched matmul

**Purpose:** Process many samples at once.

```python
import torch
A = torch.randn(8, 3, 4)
B = torch.randn(8, 4, 5)

C = A @ B
print("C.shape:", C.shape)
```

**In plain English:**
> "`(8, 3, 4) @ (8, 4, 5) = (8, 3, 5)`. The leading 8 is the batch dim — untouched. The inner 4 still cancels."

**Analogy:** 8 parallel relay races happening simultaneously. Same baton size on both sides of each race; just running 8 of them at once. The batch dim is the "which race?" index.

**What we're proving:** The `@` operator extends naturally to batched matmul. The leading dim(s) broadcast as batch; the **last two** are the actual matmul. This is how training loops process 32, 64, or 256 samples in parallel on a GPU.

**Expected output:**

```
C.shape: torch.Size([8, 3, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| 3D `@` 3D | Batched matmul, batch dim broadcasts |
| Shape rule | `(B, M, K) @ (B, K, N) → (B, M, N)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Leading 8 survives | Batch dim untouched |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Batch sizes mismatch | Use broadcasting `(1, M, K) @ (B, K, N)` |

---

### Task 7 — Use `torch.matmul` (function form)

**Purpose:** Equivalent to `@` but explicit.

```python
import torch
A = torch.randn(2, 3)
B = torch.randn(3, 4)
print(torch.matmul(A, B).shape)
```

**In plain English:**
> "`torch.matmul(A, B)` is the function form of `A @ B`. Identical result; different syntax."

**Analogy:** Two doors to the same room. Pick whichever reads better in your code — `@` for short inline expressions, `torch.matmul(...)` when matmul is one of many ops in a list.

**What we're proving:** Both forms produce identical results. Stick to one style across a codebase for readability.

**Expected output:**

```
torch.Size([2, 4])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.matmul` | Function form of `@` |

**Output decoded**

| Line | Meaning |
|---|---|
| `(2, 4)` | Same as `A @ B` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Code style | Pick one of `@` or `torch.matmul` and stay consistent |

---

### Task 8 — Build a one-line dense layer

**Purpose:** Rebuild `nn.Linear(in, out)` manually.

```python
import torch
batch, in_f, out_f = 16, 5, 3
X = torch.randn(batch, in_f)
W = torch.randn(in_f, out_f)
b = torch.randn(out_f)

Y = X @ W + b
print(Y.shape)
```

**In plain English:**
> "`X` is `(16, 5)` — 16 samples, 5 features each. `W` is `(5, 3)`. `b` is `(3,)`. `Y = X @ W + b` is `(16, 3)`."

**Analogy:** A dense layer is a small assembly line. Each of the 16 input samples runs through a fixed weight recipe (`W`), then a constant tip is added (`b`). 16 in, 16 out.

**What we're proving:** Every `nn.Linear` is *this* code — a matmul plus a broadcasted bias. The framework just wraps it and tracks gradients on `W` and `b`.

**Expected output:**

```
torch.Size([16, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `X @ W + b` | Dense layer formula |

**Output decoded**

| Line | Meaning |
|---|---|
| `(16, 3)` | 16 samples each with 3 outputs |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `nn.Linear` uses `X @ W.T` instead | True — see Task 9 for the convention |

---

### Task 9 — PyTorch's `nn.Linear` weight convention

**Purpose:** Don't trip on the framework's weight shape.

```python
import torch
import torch.nn as nn

layer = nn.Linear(in_features=5, out_features=3)
print("weight shape:", layer.weight.shape)
print("bias shape  :", layer.bias.shape)

X = torch.randn(16, 5)
print("layer(X)    :", layer(X).shape)
print("manual      :", (X @ layer.weight.T + layer.bias).shape)
```

**In plain English:**
> "PyTorch stores `nn.Linear` weights as `(out_features, in_features)` — the **reverse** of what you'd expect. So the manual form is `X @ W.T + b`, not `X @ W + b`."

**Analogy:** Like a database column convention you have to memorize. PyTorch decided "rows of `W` are outputs; columns are inputs." Inconvenient at first, but consistent — and necessary because the weights are initialized with shape `(out, in)`.

**What we're proving:** `nn.Linear(5, 3)` has `weight.shape == (3, 5)`. To replicate it by hand you must transpose: `X @ layer.weight.T + layer.bias`.

**Expected output:**

```
weight shape: torch.Size([3, 5])
bias shape  : torch.Size([3])
layer(X)    : torch.Size([16, 3])
manual      : torch.Size([16, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `nn.Linear` weight | Shape is `(out_features, in_features)` |
| Manual form | Needs `.T` |

**Output decoded**

| Line | Meaning |
|---|---|
| Same shape | Manual matches built-in |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Mental model breaks | Memorize: PyTorch weight is `(out, in)` |

---

### Task 10 — Outer product

**Purpose:** Build a matrix from two vectors.

```python
import torch
u = torch.tensor([1.0, 2.0, 3.0])
v = torch.tensor([10.0, 20.0])

outer = torch.outer(u, v)
print(outer.shape)
print(outer)
```

**In plain English:**
> "Two vectors of length `M=3` and `N=2`. The outer product is an `(M, N) = (3, 2)` matrix where cell `(i, j) = u[i] * v[j]`."

**Analogy:** A multiplication table. The `(1, 2, 3)` rows meet the `(10, 20)` columns; you fill in the grid one cell at a time by multiplying the labels.

**What we're proving:** `torch.outer(u, v)` builds a **rank-1 matrix** — the simplest non-trivial matrix you can construct. This is the foundation of low-rank approximations like **LoRA** fine-tuning, which represents weight deltas as `A @ B` where each is a thin outer-product-like matrix.

**Expected output:**

```
torch.Size([3, 2])
tensor([[10., 20.],
        [20., 40.],
        [30., 60.]])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.outer(u, v)` | `(M,) and (N,) → (M, N)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Each cell `(i, j) = u[i] * v[j]` | Outer product definition |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Used `u @ v` instead | That is dot product, not outer |

---

### Task 11 — Compute a Gram matrix

**Purpose:** Used in style transfer and analysis.

```python
import torch
X = torch.randn(5, 3)
G = X.T @ X
print(G.shape)
```

**In plain English:**
> "`X` is `(5, 3)` — 5 samples, 3 features. `X.T @ X` is `(3, 3)` — the feature-by-feature similarity matrix."

**Analogy:** A pairwise survey. For each pair of features (out of `3 × 3 = 9` pairs), you ask: *"How correlated are these two across all 5 samples?"* The result is a 3×3 grid of correlation-like scores.

**What we're proving:** Gram matrix `X.T @ X` is fundamental to **style transfer**, **covariance estimation**, **PCA**, and **kernel methods**. The diagonal is feature-self-correlation; off-diagonal is feature-pair correlation.

**Expected output:**

```
torch.Size([3, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `X.T @ X` | Gram matrix of features |

**Output decoded**

| Line | Meaning |
|---|---|
| `(3, 3)` | Square, equal to feature dim |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong direction | `X @ X.T` gives `(5, 5)` (sample-by-sample) instead |

---

### Task 12 — Scaled dot-product (preview of attention)

**Purpose:** The core of every transformer.

```python
import torch
import math

d_k = 4
Q = torch.randn(2, d_k)
K = torch.randn(3, d_k)

scores = Q @ K.T / math.sqrt(d_k)
print(scores.shape)
```

**In plain English:**
> "Compute `Q @ K.T / sqrt(d_k)`. `Q` is `(2, 4)`, `K` is `(3, 4)`. Output is `(2, 3)` — every query dotted with every key, scaled by `sqrt(d_k)`."

**Analogy:** A speed-dating event with calibration. Every query "person" gets a compatibility score with every key "person" — 2 queries × 3 keys = 6 scores. The `/ sqrt(d_k)` is the matchmaking calibration that keeps scores from blowing up before softmax.

**What we're proving:** This is the **core of every transformer**. The `Q @ K.T` step is the attention score matrix *before* softmax. Without the `sqrt(d_k)` scale, softmax saturates and gradients vanish — that's why Vaswani et al. added it in 2017.

**Expected output:**

```
torch.Size([2, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `Q @ K.T` | Pairwise similarity |
| `/ sqrt(d_k)` | Scale to prevent softmax saturation |

**Output decoded**

| Line | Meaning |
|---|---|
| `(2, 3)` | 2 queries, 3 keys, 6 scores |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Loss becomes huge | Forgot the `sqrt(d_k)` scale |

---

### Task 13 — 3D transpose (for batched attention)

**Purpose:** Real attention is 4D, and you transpose only the last two dims.

```python
import torch
A = torch.randn(8, 3, 4)
print(A.transpose(-1, -2).shape)
```

**In plain English:**
> "On 3D+ tensors, `.T` doesn't work the way you expect. Use `.transpose(-1, -2)` to swap **just the last two dims**, keeping the batch dim intact."

**Analogy:** Like flipping one page of a multi-page document. You don't want to flip the entire book — just one page. `.transpose(-1, -2)` is "flip the inner page only, leave the chapter ordering alone."

**What we're proving:** 4D attention tensors `(B, H, T, D)` need this transpose to compute `Q @ K.T`. Using `.T` would do something destructive on 4D — never use it past 2D.

**Expected output:**

```
torch.Size([8, 4, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `A.transpose(-1, -2)` | Swap last two dims, keep batch |

**Output decoded**

| Line | Meaning |
|---|---|
| `(8, 4, 3)` | Batch preserved, inner swapped |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Used `.T` on 3D | Only swaps the first and last; use `.transpose(-1, -2)` |

---

### Task 14 — Einsum for explicit matmul

**Purpose:** `einsum` makes shape transformations literal.

```python
import torch
A = torch.randn(3, 4)
B = torch.randn(4, 5)

C = torch.einsum("ij,jk->ik", A, B)
print(C.shape)
```

**In plain English:**
> "`'ij,jk->ik'` says: A is shape `(i, j)`. B is shape `(j, k)`. Output is shape `(i, k)`. The letter `j` appears on both inputs but not on the output — so it's the **contraction dim** that gets summed over."

**Analogy:** Einstein's tensor notation in code. Subscripts that repeat get summed; subscripts that survive go into the output. It's matmul written like physics.

**What we're proving:** `einsum` makes complex reshape + matmul patterns readable. Modern research code (transformers, mixture-of-experts, attention variants) uses einsum heavily because it self-documents the shape transformation.

**Expected output:**

```
torch.Size([3, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `"ij,jk->ik"` | Letters match dim positions; repeated letters get summed |

**Output decoded**

| Line | Meaning |
|---|---|
| `(3, 5)` | Same as `A @ B`, written explicitly |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Letter typo | Make sure left-side letters match input dims; repeated letters get summed |

---

## Task 15 — Human-English Breakdown: Reading Matmul Shapes

The big idea:
> Every layer in a deep network is a matmul. Read each one as a **shape sentence**.

---

### Lab 15a — Sentence template

When you see `Y = X @ W`:

1. Read `X.shape`. Say: *"X is shape `(..., M, K)`."*
2. Read `W.shape`. Say: *"W is shape `(K, N)`."*
3. Confirm `K` matches.
4. Say: *"Y will be shape `(..., M, N)`."*

**Analogy:** Like reading sheet music. Once you know the key signature, you can predict every note without playing them.

---

### Lab 15b — One-layer MLP

```python
import torch
X = torch.randn(32, 784)
W = torch.randn(784, 128)
print((X @ W).shape)
```

**Sentence:**
> "`(32, 784)` at `(784, 128)` gives `(32, 128)`."

The 784s touch and cancel. The 32 and the 128 survive.

---

### Lab 15c — Two-layer MLP

```python
import torch
X = torch.randn(32, 784)
W1 = torch.randn(784, 128)
W2 = torch.randn(128, 10)
print((X @ W1 @ W2).shape)
```

**Sentence:**
> "First `(32, 784) @ (784, 128)` gives `(32, 128)`. Then `(32, 128) @ (128, 10)` gives `(32, 10)`."

**What we are proving:** Chained matmuls read left-to-right. The intermediate shape always becomes the new "X" for the next step.

---

### Lab 15d — Add an activation

```python
import torch
X = torch.randn(32, 784)
W1 = torch.randn(784, 128)
W2 = torch.randn(128, 10)

h = torch.relu(X @ W1)
y = h @ W2
print(y.shape)
```

**Sentence:**
> "Activations preserve shape. Only matmuls and broadcasts change it."

**Analogy:** Activations are filters on the same photo. The image stays the same size; only the pixel values change.

---

### Lab 15e — Batched attention preview

```python
import torch
import math

B, H, T, D = 2, 4, 5, 8
Q = torch.randn(B, H, T, D)
K = torch.randn(B, H, T, D)
scores = Q @ K.transpose(-1, -2) / math.sqrt(D)
print(scores.shape)
```

**Sentence:**
> "Batched 4D matmul: `(B, H, T, D) @ (B, H, D, T) → (B, H, T, T)`. The D's touch and cancel."

The (B, H) part rides along as a "batch of batches"; the last two dims do the actual matmul.

---

### Lab 15f — Read a CNN flatten

```python
import torch
feat = torch.randn(32, 64, 7, 7)
flat = feat.flatten(start_dim=1)
print(flat.shape)
```

**Sentence:**
> "Flatten everything from dim 1 onward into one big feature dim. `(32, 64*7*7) = (32, 3136)`. Now ready for `nn.Linear(3136, num_classes)`."

**Analogy:** Like collapsing a 3D origami crane into a flat sheet. Same paper, much easier to feed into a printer.

---

### Lab 15g — Spot a bad matmul before running it

```python
import torch
X = torch.randn(32, 784)
W = torch.randn(64, 784)
```

**Sentence:**
> "X is `(32, 784)`. W is `(64, 784)`. Inner dims (`784` and `64`) do not match. Need `X @ W.T → (32, 64)`."

**What we are proving:** Read the shapes *before* running. Catching this with your eyes saves debugging time.

---

### Lab 15h — When to use einsum

Use einsum when the shape transformation is hard to read with `@`:

```python
import torch
A = torch.randn(2, 3, 4)
B = torch.randn(2, 4, 5)
C = torch.einsum("bij,bjk->bik", A, B)
print(C.shape)
```

**Sentence:**
> "For each batch `b`, multiply `(i, j)` by `(j, k)` to get `(i, k)`. Result is `(b, i, k) = (2, 3, 5)`."

---

### Lab 15i — Final mental model

Every matmul is a **shape sentence**. If you can speak the sentence, you can predict the output. If you cannot, print the input shapes first — then read them out loud.

---

### Task 16 — Linear layer with explicit `nn.Linear`

**Purpose:** Confirm the framework version matches your understanding.

```python
import torch
import torch.nn as nn

linear = nn.Linear(10, 20)
x = torch.randn(64, 10)
print(linear(x).shape)
```

**In plain English:**
> "Build `nn.Linear(10, 20)`. Pass a `(64, 10)` input. Get `(64, 20)` output."

**Analogy:** A pre-packaged dense layer. PyTorch did the matmul + bias for you, initialized the weights, and is tracking gradients on them. You just type one line.

**What we're proving:** 99% of your dense layers in production should use `nn.Linear`. You only build it from scratch (Task 8) to understand what's inside the box.

**Expected output:**

```
torch.Size([64, 20])
```

**Switches**

| Token | Meaning |
|---|---|
| `nn.Linear(in, out)` | Wraps `X @ W.T + b` |

**Output decoded**

| Line | Meaning |
|---|---|
| `(64, 20)` | Standard dense layer output |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Reversed `in_features` / `out_features` | Read the constructor twice |

---

### Task 17 — Manual softmax on attention logits

**Purpose:** Combine matmul with element-wise math.

```python
import torch
import math

Q = torch.randn(2, 4, 8)
K = torch.randn(2, 4, 8)
V = torch.randn(2, 4, 8)

scores = Q @ K.transpose(-1, -2) / math.sqrt(8)
weights = torch.softmax(scores, dim=-1)
out = weights @ V
print(out.shape)
```

**In plain English:**
> "Compute `scores = Q @ K.T / sqrt(d)`. Apply softmax along the last dim. Multiply `weights @ V`. Result has the same shape as Q."

**Analogy:** A weighted voting system. Each query asks every key for a "vote weight," normalizes the votes via softmax (so they sum to 1), then uses those weights to combine the values into a single output per query.

**What we're proving:** This is **full single-head attention in 4 lines**. Multi-head is just doing this in parallel across the head dimension (Task 18).

**Expected output:**

```
torch.Size([2, 4, 8])
```

**Switches**

| Token | Meaning |
|---|---|
| `softmax(scores, dim=-1)` | Normalize along last dim |
| Final `weights @ V` | Apply attention to values |

**Output decoded**

| Line | Meaning |
|---|---|
| Same as input shape | Attention is shape-preserving |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Softmax over wrong dim | Always `dim=-1` for attention |

---

### Task 18 — Multi-head attention reshape

**Purpose:** Real transformer head splitting.

```python
import torch

B, T, D = 2, 5, 16
H = 4
d_head = D // H

x = torch.randn(B, T, D)
q = x.reshape(B, T, H, d_head).transpose(1, 2)
print(q.shape)
```

**In plain English:**
> "Take `(B, T, D) = (2, 5, 16)`. Split `D` into `H=4` heads of size `d_head=4`. Reshape to `(B, T, H, d_head)`, then transpose to `(B, H, T, d_head)`."

**Analogy:** Splitting a wide highway (`D=16`) into 4 parallel lanes (`d_head=4` each). Each lane processes the same input independently. After attention runs in each lane, you merge the lanes back into the highway.

**What we're proving:** This is the **only "trick"** in multi-head attention. The actual attention math is unchanged — you just run it `H` times in parallel via reshape. Cheap, effective, and the reason transformers scale.

**Expected output:**

```
torch.Size([2, 4, 5, 4])
```

**Switches**

| Token | Meaning |
|---|---|
| `reshape(B, T, H, d_head)` | Split the model dim into `H` heads |
| `.transpose(1, 2)` | Bring head to dim 1 |

**Output decoded**

| Line | Meaning |
|---|---|
| `(B, H, T, d_head)` | Standard MHA layout |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `D % H != 0` | `d_model` must be divisible by `num_heads` |

---

### Task 19 — Debug a real shape mismatch

**Purpose:** Interview classic in a multi-layer model.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

x = torch.randn(32, 28, 28)
try:
    y = model(x)
except RuntimeError as e:
    print("error:", e)

x = x.flatten(start_dim=1)
y = model(x)
print("fixed y.shape:", y.shape)
```

**In plain English:**
> "Build a Sequential of Linears expecting `(32, 784)` input. Pass `(32, 28, 28)`. It fails. Fix it with `x.flatten(start_dim=1)`."

**Analogy:** Like trying to insert a folded 3D Tetris piece into a 2D Tetris board. Flatten the piece first, then it slides in.

**What we're proving:** This is **the** shape error in junior ML interviews. The fix is always `.flatten(start_dim=1)` — it preserves the batch dim and flattens everything else into one feature dim.

**Expected output:**

```
error: mat1 and mat2 shapes cannot be multiplied (28x28 and 784x128)
fixed y.shape: torch.Size([32, 10])
```

**Switches**

| Token | Meaning |
|---|---|
| `x.flatten(start_dim=1)` | Turn `(32, 28, 28)` into `(32, 784)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Error | Forgot to flatten |
| Fixed | Now matches the model's input |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Same error with `x.flatten()` | Default flattens batch dim too; use `start_dim=1` |

---

### Task 20 — Interview scenario: hand-derived attention from scratch

**Task statement:** *"Implement scaled dot-product attention from scratch and verify against PyTorch."*

```python
import torch
import torch.nn.functional as F
import math

B, T, D = 2, 5, 8
Q = torch.randn(B, T, D)
K = torch.randn(B, T, D)
V = torch.randn(B, T, D)

def attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-1, -2) / math.sqrt(d_k)
    weights = torch.softmax(scores, dim=-1)
    return weights @ V

out_hand = attention(Q, K, V)
out_torch = F.scaled_dot_product_attention(Q, K, V)
print("close:", torch.allclose(out_hand, out_torch, atol=1e-6))
```

**In plain English:**
> "Build scaled dot-product attention as a 4-line function. Compare your output to `F.scaled_dot_product_attention`. They should be numerically identical."

**Analogy:** Reverse-engineering ChatGPT's secret sauce. You just wrote the **kernel of every transformer** — the same 4-line code that powers GPT, BERT, T5, Llama, and Mistral.

**What we're proving:** Every modern LLM contains this exact 4-line function (with masking, KV-caching, and Flash variants added on top). Build it once from scratch and you'll never be intimidated by attention again.

**Expected output:**

```
close: True
```

**Step-by-step rationale**

| Step | Why |
|---|---|
| `Q @ K.T` | Pairwise similarity scores |
| `/ sqrt(d_k)` | Scale to keep softmax in a sane range |
| `softmax(dim=-1)` | Probabilities over keys per query |
| `weights @ V` | Weighted sum of values |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Not close | Forgot the scale or did softmax on the wrong dim |

---

## 🔍 Matmul Decision Guide

```
Need to multiply two tensors?
  +-- Are both 1D? -> @ -> dot product (scalar)
  +-- One 2D, one 1D? -> @ -> matrix-vector
  +-- Both 2D? -> @ -> matrix-matrix
  +-- Both 3D+ with same batch dim? -> @ -> batched matmul
  +-- Need explicit dim contraction? -> torch.einsum

Inner dims do not match?
  -> Transpose one of them.
     `.T` for 2D, `.transpose(-1, -2)` for 3D+.

Used `nn.Linear` and got a shape error?
  -> Remember weight is (out, in), so manual form needs `.T`.
```

---

## ✅ Lab Checklist (20 Tasks)

- [ ] 01 Dot product with `@`
- [ ] 02 Matrix times vector
- [ ] 03 Matrix times matrix
- [ ] 04 Identity matrix sanity check
- [ ] 05 Transpose with `.T`
- [ ] 06 Batched matmul on 3D tensors
- [ ] 07 `torch.matmul` function form
- [ ] 08 Hand-rolled dense layer
- [ ] 09 `nn.Linear` weight convention
- [ ] 10 Outer product
- [ ] 11 Gram matrix
- [ ] 12 Scaled dot product (attention preview)
- [ ] 13 3D transpose with `.transpose(-1, -2)`
- [ ] 14 Einsum
- [ ] 15 Read matmul shapes as sentences
- [ ] 16 `nn.Linear` direct
- [ ] 17 Attention with manual softmax
- [ ] 18 Multi-head reshape
- [ ] 19 Debug a real shape mismatch in a Sequential
- [ ] 20 Build scaled dot-product attention from scratch

---

## ⚠️ Common Pitfalls

| Mistake | Symptom | Fix |
|---|---|---|
| Inner dims don't match | Cannot multiply | Transpose one |
| `nn.Linear` weight confusion | Reverse shapes | Weight is `(out, in)` |
| Forgot to flatten before Linear | "shapes cannot be multiplied" | `x.flatten(start_dim=1)` |
| Used `.T` on 3D | Unexpected shape | Use `.transpose(-1, -2)` |
| Forgot `sqrt(d_k)` in attention | Loss spikes | Scale before softmax |
| Softmax on wrong dim | Garbage weights | Always `dim=-1` in attention |
| Einsum letter mismatch | Cryptic error | Each letter must appear consistently |

---

## 🎯 Career & Interview Strategy

**Self-learner**
- Memorize the matmul law: **inner dims cancel, outer dims survive.**

**Kaggle / portfolio**
- 90% of model classes are just chained matmuls and activations. Read shapes as sentences.

**ML Engineer interview**
- *"What shape comes out of this layer?"* is asked on every screen. Practice with Task 15.

**AI Engineer (LLM)**
- Tasks 17 and 20 are word-for-word what every junior LLM engineer must build during onboarding.

**Research**
- Einsum (Task 14) is the language of modern research code. Get fluent so you can read FlashAttention, Llama, and Mistral source.

---

## 🔗 Related Labs

| Lab | Connection |
|---|---|
| [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes) | Prereq |
| [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations) | Element-wise + reductions used here |
| [`dl-broadcasting`](https://github.com/kelvintechnical/dl-broadcasting) | Bias addition uses broadcasting on matmul output |
| [`dl-indexing-and-slicing`](https://github.com/kelvintechnical/dl-indexing-and-slicing) | Pre-matmul reshapes |

---

## 👤 Author

**Kelvin R. Tobias**
[kelvinintech.com](https://kelvinintech.com) · [GitHub](https://github.com/kelvintechnical) · [LinkedIn](https://www.linkedin.com/in/kelvin-r-tobias-211949219)
