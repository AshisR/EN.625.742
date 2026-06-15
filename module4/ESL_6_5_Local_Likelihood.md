# ESL Section 6.5 — Local Likelihood and Other Models

## The Big Picture

Local regression (Sections 6.1–6.4) fits a polynomial **locally** around a query point x₀ by minimizing a **weighted least squares** criterion. The weights come from a kernel K_λ(x₀, xᵢ) that gives nearby points more influence.

Section 6.5 asks: *what if our model isn't just least squares?* Many statistical models—logistic regression, Poisson regression, Cox models—are fit by **maximizing a log-likelihood** rather than minimizing squared error. The local likelihood idea extends kernel smoothing to *all* of these models by replacing the global log-likelihood with a **kernel-weighted local log-likelihood**.

---

## 6.5.1 From Global to Local Likelihood

### Global parametric fitting (review)

In a standard parametric model, we assume the distribution of Y given X = x depends on a parameter θ. We find a **single global** θ̂ by maximizing:

```
ℓ(θ) = Σᵢ log p(yᵢ ; θ)
```

This θ̂ is the same everywhere — it doesn't adapt to where you are in the feature space.

### The local likelihood idea

Now suppose we let θ vary smoothly with x. Around a query point x₀, we model θ(x) as a low-degree polynomial in (x − x₀):

```
θ(x) = α  +  βᵀ(x − x₀)      [local linear]
```

(Higher-degree terms can be added, but local linear is the workhorse.)

We estimate α and β by maximizing the **kernel-weighted local log-likelihood**:

```
ℓ_local(α, β; x₀) = Σᵢ K_λ(x₀, xᵢ) · log p(yᵢ ; α + βᵀ(xᵢ − x₀))
```

The fitted value of θ at x₀ is just α̂(x₀) — the intercept of the local fit.

**Key intuitions:**
- Points near x₀ get high weight; far-away points contribute little.
- We fit a *new* (α, β) for *every* query point x₀.
- When K is uniform (equal weights everywhere) and the model is linear regression, this reduces to ordinary OLS.
- The bandwidth λ controls bias–variance tradeoff just as in local regression.

---

## 6.5.2 Local Logistic Regression (The Main Example)

### Setup

Binary outcome Y ∈ {0, 1}. The global logistic model is:

```
log [ p(x) / (1 − p(x)) ]  =  xᵀβ    →   p(x) = 1 / (1 + e^{−xᵀβ})
```

The log-likelihood for one observation is:

```
log p(y ; θ)  =  y·θ − log(1 + eᶿ)
```

where θ = log-odds = log[p/(1−p)].

### Local linear logistic regression

At query point x₀, model the log-odds as linear in (x − x₀):

```
θ(x) = α + β(x − x₀)      (univariate x for clarity)
```

Maximize the local log-likelihood:

```
ℓ_local(α, β; x₀)  =  Σᵢ K_λ(x₀, xᵢ) · [ yᵢ(α + β(xᵢ − x₀)) − log(1 + e^{α + β(xᵢ − x₀)}) ]
```

Taking partial derivatives and setting to zero gives the **score equations**:

```
∂ℓ/∂α = Σᵢ Kᵢ · [ yᵢ − p̂(xᵢ) ]                    = 0
∂ℓ/∂β = Σᵢ Kᵢ · [ yᵢ − p̂(xᵢ) ] · (xᵢ − x₀)        = 0
```

where Kᵢ = K_λ(x₀, xᵢ) and p̂(xᵢ) = 1 / (1 + e^{−(α̂ + β̂(xᵢ − x₀))}).

These are *nonlinear* equations — solve via Newton–Raphson (iteratively reweighted least squares, IRLS).

**The estimate of p(x₀) is:**

```
p̂(x₀)  =  1 / (1 + e^{−α̂(x₀)})
```

### Worked numerical example

Suppose we have 5 observations with x ∈ [0, 5]:

| i | xᵢ | yᵢ |
|---|----|----|
| 1 | 0  | 0  |
| 2 | 1  | 0  |
| 3 | 2  | 1  |
| 4 | 3  | 1  |
| 5 | 5  | 1  |

**Query point: x₀ = 2, bandwidth λ = 1.5 (Gaussian kernel)**

```
K_λ(x₀, xᵢ)  =  exp( −(xᵢ − x₀)² / (2λ²) )
```

Compute weights:

```
K(2,0) = exp(−4/4.5) ≈ 0.411
K(2,1) = exp(−1/4.5) ≈ 0.800
K(2,2) = exp( 0/4.5) = 1.000
K(2,3) = exp(−1/4.5) ≈ 0.800
K(2,5) = exp(−9/4.5) ≈ 0.135
```

The weighted local log-likelihood (at initial guess α=0, β=0):

```
ℓ₀  =  Σ Kᵢ · [ yᵢ·0 − log(2) ]
     =  −log(2) · (0.411 + 0.800 + 1.000 + 0.800 + 0.135)
     =  −0.693 · 3.146  ≈  −2.18
```

After IRLS converges (say α̂ ≈ 1.1, β̂ ≈ 0.8):

```
p̂(x₀ = 2)  =  1 / (1 + e^{−1.1})  ≈  0.75
```

Compare this to a global logistic fit on all 5 points (ignoring distance) which might give p̂(2) ≈ 0.60 — the local fit is more responsive to the local cluster of 1s around x=2.

---

## 6.5.3 General Form and Other Likelihood Models

### The general recipe

Given any log-likelihood ℓ(θ; y), the local fit at x₀ is:

```
maximize over (α, β):
    Σᵢ K_λ(x₀, xᵢ) · ℓ( α + βᵀ(xᵢ − x₀) ; yᵢ )
```

The fitted parameter at x₀ is α̂(x₀).

### Local Poisson regression

For count data Y ∈ {0,1,2,...}:

```
log p(y ; μ)  =  y·log(μ) − μ − log(y!)
```

Model log μ(x) locally: θ(x) = log μ(x) = α + β(x − x₀).

Local log-likelihood:

```
Σᵢ Kᵢ · [ yᵢ(α + β(xᵢ − x₀)) − exp(α + β(xᵢ − x₀)) ]
```

Score equations:

```
∂ℓ/∂α  =  Σᵢ Kᵢ · (yᵢ − μ̂(xᵢ))            = 0
∂ℓ/∂β  =  Σᵢ Kᵢ · (yᵢ − μ̂(xᵢ))(xᵢ − x₀)  = 0
```

Fitted mean at x₀: μ̂(x₀) = exp(α̂(x₀)).

### Local proportional hazards (survival)

ESL also mentions extending this to **varying-coefficient Cox models** where the hazard ratio β(x) changes with a covariate x. The partial likelihood is kernel-weighted in the same spirit.

---

## 6.5.4 Multivariate x (Multiple Predictors)

When X ∈ ℝᵖ, the local linear model becomes:

```
θ(x) = α + βᵀ(x − x₀)
```

where β ∈ ℝᵖ. The local log-likelihood is:

```
Σᵢ K_λ(x₀, xᵢ) · ℓ( α + βᵀ(xᵢ − x₀) ; yᵢ )
```

**Curse of dimensionality warning:** In p dimensions, a kernel of bandwidth λ covers a ball of volume ∝ λᵖ. To capture a fixed fraction of the data, λ must grow with p, which means the "local" neighborhood is actually quite large — the local fit borrows heavily from distant points and the bias can be severe. This is why local likelihood (and local regression generally) is most effective in p = 1 or 2 dimensions.

**Remedies discussed in ESL:**
- Structured local models (e.g., varying-coefficient models)
- Assuming β is global but α varies locally
- Fitting additive local models

---

## 6.5.5 Varying-Coefficient Models

A natural special case: only the **intercept** varies, not the slope:

```
θ(x) = α(x)  +  β₀ᵀ z
```

Here z is a fixed set of predictors with global coefficient β₀, and α(x) is a smooth function of a single index variable x estimated by kernel smoothing.

This is sometimes written as:

```
Y  =  α(x)·1  +  β₁(x)·z₁  +  β₂(x)·z₂  +  ε
```

where the βⱼ(x) are smooth functions estimated jointly. Each βⱼ(x) is the "coefficient" on zⱼ that is *allowed to vary* with x.

**Estimation**: expand each βⱼ(x) locally around x₀ and maximize the kernel-weighted log-likelihood jointly over all coefficients. This is again solved by IRLS.

---

## 6.5.6 Bias–Variance in Local Likelihood

The same bias–variance tradeoff from local polynomial regression carries over:

| Bandwidth λ | Bias | Variance |
|-------------|------|----------|
| Small       | Low  | High (few points contribute) |
| Large       | High | Low (nearly global fit) |

For local *logistic* regression, the bias of the log-odds estimate α̂(x₀) is approximately:

```
Bias[α̂(x₀)] ≈ (λ²/2) · α''(x₀) · ∫u² K(u) du      [for local linear]
```

This parallels the local regression result. Local linear (degree 1) has lower bias than local constant (degree 0) near boundaries for the same reason as in standard local regression.

The optimal bandwidth minimizes the mean integrated squared error (or MISE on the probability scale for logistic), and in practice is chosen by **leave-one-out cross-validation** on the deviance:

```
CV(λ)  =  −2 Σᵢ log p(yᵢ ; θ̂_{−i}(xᵢ))
```

where θ̂_{−i} is the local fit at xᵢ with observation i left out.

---

## 6.5.7 Connecting to Other Methods

| Method | θ model | Loss / Likelihood |
|--------|---------|-------------------|
| Local regression | E[Y\|x] = μ(x) | Weighted LS = Gaussian ℓ |
| Local logistic | log-odds(x) = α(x) | Weighted binomial ℓ |
| Local Poisson | log μ(x) = α(x) | Weighted Poisson ℓ |
| Kernel density estimation | log f(x) | Special case of local constant Gaussian ℓ |
| Local LDA | Linear discriminant | Kernel-weighted Gaussian class likelihoods |

**Kernel density estimation as local likelihood**: fitting a local constant to the log-density log f(x) ≈ α is exactly Parzen kernel density estimation. This unifying view is one of the elegances of the local likelihood framework.

---

## Summary

1. **Local likelihood** replaces the global log-likelihood with a kernel-weighted version. Every query point x₀ gets its own set of parameters (α, β) estimated from nearby data.
2. The **intercept α̂(x₀)** is the key output — it's the smoothed estimate of θ(x₀).
3. For **logistic regression**, this gives a flexible nonparametric estimate of P(Y=1|X=x) without assuming a global linear decision boundary.
4. For **Poisson regression**, it gives a flexible estimate of the conditional mean count λ(x).
5. Estimation is done via **IRLS** (iteratively reweighted least squares), the same algorithm used for GLMs but with kernel weights folded in.
6. **Bandwidth selection** via cross-validated deviance is the practical tool for controlling smoothness.
7. **High dimensions** are problematic — local likelihood shines in 1–2 dimensions or in structured models (varying coefficients).
