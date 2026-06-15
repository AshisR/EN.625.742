# Local LDA Algorithm — Technical Reference

**Course:** EN.625.742 · Module 4  
**Dataset:** ZIP handwritten digits (16×16 pixels, 10 classes, 7291 train / 2007 test)  
**Reference:** *Elements of Statistical Learning* §6.5 — Local Likelihood and Other Models

---

## Overview

Local LDA adapts standard Linear Discriminant Analysis to be **query-point-specific**.
Instead of fitting a single global LDA on all training data, a fresh LDA is fitted
for every query point x₀ using only its nearest neighbours, each weighted by a
Gaussian kernel. This allows the decision boundary to vary smoothly across the
feature space rather than being fixed globally.

**Key idea:** for each query point x₀:
1. Select the `top_k` nearest training points.
2. Weight them by a Gaussian kernel of bandwidth λ — close points get high weight, far points get near-zero weight.
3. Fit a weighted LDA on that local neighbourhood.
4. Predict the class with the highest linear discriminant score.

**Bias-variance tradeoff:**
- Small λ → very local, low bias, high variance (few effective training points)
- Large λ → approaches global LDA, higher bias, lower variance

**Bandwidth calibration:** In p-dimensional pixel space, nearest-neighbour squared
distances scale as O(p). For the ZIP dataset (p=256), typical nearest-neighbour
d² values are 20–140. Bandwidths below ~1.0 cause all kernel weights to underflow
to machine zero, collapsing every prediction to the majority class. A practical
rule of thumb is λ ≈ √(median nearest-neighbour d²) ≈ √50 ≈ 7.

---

## Source Functions

| Function | File | Role |
|---|---|---|
| `load_zip(path)` | `mod4Roy.ipynb` | Load ZIP digit file → `X (n, 256)`, `y (n,)` |
| `find_data_dir()` | `mod4Roy.ipynb` | Locate data files regardless of kernel launch directory |
| `_gaussian_weights(d2, lam)` | `mod4Roy.ipynb` | Convert squared distances to kernel weights |
| `_lda_scores(x0, X_loc, y_loc, w, classes)` | `mod4Roy.ipynb` | Fit weighted LDA on one neighbourhood, return discriminant scores |
| `precompute_neighbours(X_query, X_train, top_k)` | `mod4Roy.ipynb` | Batch D2 matrix + vectorised argpartition — lambda-independent, call once per dataset |
| `_predict_from_neighbours(X_train, y_train, X_query, D2_top, IDX, lam)` | `mod4Roy.ipynb` | Inner prediction loop: kernel weights + LDA only, using pre-computed neighbours |
| `local_lda_predict(X_train, y_train, X_query, lam, top_k)` | `mod4Roy.ipynb` | Convenience wrapper for single-λ calls; calls both functions above internally |
| `run_lambda_sweep(...)` | `mod4Roy.ipynb` | Precomputes neighbours once, then calls `_predict_from_neighbours` per λ |

---

## Dependent Functions Detail

### `_gaussian_weights(d2, lam)`

```
Input  : d2   (top_k,)  pre-computed squared Euclidean distances
         lam  float     bandwidth λ
Output : w    (top_k,)  kernel weights in (0, 1]
```

Formula:
```
wᵢ = exp(−d²ᵢ / 2λ²)
```

- A point exactly at x₀ (d²=0) receives weight 1.0.
- Weight decays exponentially; points beyond ~2λ contribute negligibly.
- If λ is too small relative to the data's inter-point distances, all weights
  underflow to zero and the model must fall back to the majority class.

---

### `_lda_scores(x0, X_loc, y_loc, w, classes)`

```
Input  : x0      (p,)         query point
         X_loc   (top_k, p)   local neighbourhood features
         y_loc   (top_k,)     local neighbourhood labels
         w       (top_k,)     Gaussian kernel weights
         classes (K,)         sorted unique class labels (K=10)
Output : scores  (K,)         discriminant score per class; -inf if πⱼ ≈ 0
```

Internally computes five quantities for each class j:

**(a) Weighted prior**
```
πⱼ = Σᵢ wᵢ · 𝟙[yᵢ=j]  /  Σᵢ wᵢ
```

**(b) Weighted class mean**
```
μⱼ = Σᵢ wᵢ · xᵢ · 𝟙[yᵢ=j]  /  Σᵢ wᵢ · 𝟙[yᵢ=j]
```

**(c) Weighted within-class covariance**
```
Σⱼ = (Xⱼᵀ · diag(wⱼ) · Xⱼ) / sw_j  −  μⱼμⱼᵀ
```
where Xⱼ are the rows of X_loc belonging to class j, and sw_j = Σᵢ wᵢ·𝟙[yᵢ=j].

**(d) Pooled covariance**
```
Σ_pool = Σⱼ sw_j · Σⱼ  /  total_w  +  ε·I        ε = 1e-6
```
The εI regularisation term prevents singularity when some classes have too few
or too similar local points.

**(e) Linear discriminant score**
```
δⱼ(x₀) = x₀ᵀ Σ_pool⁻¹ μⱼ  −  ½ μⱼᵀ Σ_pool⁻¹ μⱼ  +  log πⱼ
```

---

## Full Data Flow

### `precompute_neighbours` — lambda-independent step (called once per dataset)

```
Inputs
  X_query  (m, p)    query images
  X_train  (n, p)    training images
  top_k    int       neighbourhood size (default 80)

STEP 1 — Batch squared distances
  D2 ← euclidean_distances(X_query, X_train, squared=True)    shape (m, n)
  ┌─ Single BLAS dgemm: ‖x₀ − xᵢ‖² = ‖x₀‖² + ‖xᵢ‖² − 2 x₀·xᵢ
  └─ Replaces m separate dot products with one matrix multiply.

STEP 2 — Vectorised top-k selection
  IDX    ← argpartition(D2, k−1, axis=1)[:, :k]              shape (m, k)
  D2_top ← D2[arange(m)[:, None], IDX]                       shape (m, k)
  ┌─ argpartition across all rows at once — O(n) per row,
  └─ no full sort needed (order within the top-k is irrelevant).

Output
  D2_top  (m, k)   squared distances to each query's k nearest neighbours
  IDX     (m, k)   corresponding indices into X_train
```

---

### `_predict_from_neighbours` — per-λ step (called once per lambda)

```
Inputs
  X_train  (n, p)    n=7291  training images, p=256 pixels each
  y_train  (n,)              integer class labels 0–9
  X_query  (m, p)    m=2007  query images
  D2_top   (m, k)            pre-computed squared distances  ← from above
  IDX      (m, k)            pre-computed neighbour indices  ← from above
  lam      float             Gaussian kernel bandwidth λ

For each query point x₀  (row i)

  STEP 1 — Retrieve pre-computed neighbourhood
    idx   ← IDX[i]           shape (k,)
    X_loc ← X_train[idx]     shape (k, p)
    y_loc ← y_train[idx]     shape (k,)
    d2    ← D2_top[i]        shape (k,)

  STEP 2 — Gaussian kernel weights  [calls _gaussian_weights]
    w       ← exp(−d2 / 2λ²)                        shape (k,)
    total_w ← w.sum()                               scalar

    if total_w ≤ 1e-12:
        preds[i] ← fallback                         ← EARLY EXIT
        continue
    ┌─ Guard against λ too small: all weights underflow to 0.
    └─ Fallback predicts the majority class in y_train.

  STEP 3 — Weighted LDA on neighbourhood  [calls _lda_scores]
    scores ← _lda_scores(x0, X_loc, y_loc, w, classes)   shape (K,)
    ┌─ Internally: weighted priors πⱼ, weighted means μⱼ,
    │  weighted per-class covariances Σⱼ, pooled Σ_pool,
    └─ discriminant scores δⱼ(x₀) for all K classes.

  STEP 4 — Predict
    preds[i] ← classes[ argmax_j scores[j] ]

Output
  preds  (m,)   predicted class label for each query point
```

---

### `run_lambda_sweep` — orchestration

```
precompute_neighbours(X_train, X_train, top_k)  →  D2_tr, IDX_tr   [once]
precompute_neighbours(X_test,  X_train, top_k)  →  D2_te, IDX_te   [once]

for lam in lambdas:
    _predict_from_neighbours(..., D2_tr, IDX_tr, lam)   # train predictions
    _predict_from_neighbours(..., D2_te, IDX_te, lam)   # test predictions
```

The distance matrix is computed **twice total** regardless of how many
lambda values are in the sweep (once for train, once for test).
Previously it was recomputed **2 × len(lambdas)** times.

---

## Mathematical Interpretation

The discriminant score δⱼ(x₀) is the **log-posterior** of class j given x₀,
under the assumption that each class follows a multivariate Gaussian with a
shared (pooled) covariance matrix:

```
log P(y=j | x₀)  ∝  log P(x₀ | y=j) + log P(y=j)

                  =  −½ (x₀ − μⱼ)ᵀ Σ_pool⁻¹ (x₀ − μⱼ)  +  log πⱼ  +  const

                  =  x₀ᵀ Σ_pool⁻¹ μⱼ  −  ½ μⱼᵀ Σ_pool⁻¹ μⱼ  +  log πⱼ  +  const
                     ───────────────────────────────────────────────────────────
                     This is δⱼ(x₀). The x₀ᵀ Σ_pool⁻¹ x₀ term is the same
                     for every class so it cancels in the argmax and is dropped.
```

The decision boundary between any two classes j and k is the set of x₀ where
δⱼ(x₀) = δₖ(x₀), which is a **linear** function of x₀ — hence *Linear* DA.

What makes it **local** is that μⱼ, Σ_pool and πⱼ are all re-estimated from
scratch for every query point using only the `top_k` nearest neighbours,
each down-weighted by the Gaussian kernel. A far-away training point contributes
almost nothing; a nearby one contributes close to its full weight.

---

## Known Hard Cases (ZIP dataset)

| Confusion | Errors | Reason |
|---|---|---|
| 3 → predicted 5 | 13 | Both share an identical upper-right curve; difference is in the bottom stroke, which occupies only a few pixels at 16×16 |
| 8 → predicted 0 | 4 | Upper loop of an 8 alone resembles a 0 |
| 8 → predicted 3 | 4 | Lower-right curve of an 8 resembles a 3 |
| 1 → predicted 4 | 7 | Handwritten 1s with a horizontal base look like 4s |

Within pure local LDA, the two tunable levers are:
- **λ** — controls effective neighbourhood size via kernel decay
- **top_k** — controls how many points the local covariance is estimated from

---

## Computational Complexity

| Stage | Cost | When |
|---|---|---|
| `precompute_neighbours` — distance matrix | O(m · n · p) | **Once per dataset** |
| `precompute_neighbours` — argpartition | O(m · n) | **Once per dataset** |
| `_predict_from_neighbours` — weighted covariance per query | O(k · p²) × m | Per λ |
| `_predict_from_neighbours` — matrix inversion per query | O(p³) × m | Per λ |
| **Total for L-lambda sweep** | **O(m·n·p + L·m·(k·p²+p³))** | vs O(L·m·n·p) naively |

**Concrete estimate** with n=7291, m=2007, p=256, k=80, L=5 lambdas:
```
precompute_neighbours (×2 datasets):  2 × 2007 × 7291 × 256  ≈  7.5 billion FLOPs
                                       (paid once, not once per λ)

Per-λ prediction (×5):
  Covariance:  5 × 2007 × 80 × 256²  ≈  53 billion FLOPs
  Inversion:   5 × 2007 × 256³       ≈ 168 billion FLOPs

Naïve (recomputing distances per λ):
  Distance:    10 × 2007 × 7291 × 256 ≈  75 billion FLOPs  ← eliminated
```

The distance step was previously recomputed 10× (train + test for each of 5 λ
values) for ~75 billion FLOPs of wasted work. With `precompute_neighbours`
it is paid once for ~7.5 billion FLOPs — a **10× reduction** in the most
memory-bandwidth-intensive stage of the computation.
