# Classification & probability — from a vague question to a distribution

**Date:** 22 July 2026
**Previous session:** 2-layer MLP, tanh hidden layer, regression output
**Mentor's word for this task:** *adventurous*

---

## 0. The one-sentence summary

> A model is a **scoring function** plus a **normalizer**. Learning is optional scaffolding bolted on afterwards.

Everything below is an unpacking of that sentence.

---

## 1. The problem

Take a question that contains **no numbers at all**:

> Why does a general person use an LLM to write code?

and force it through a defined mathematical pipeline until it comes out as **three numbers that sum to 1** — the probability of each candidate reason — with every intermediate step being a nameable object.

The topic is deliberately disposable. It could have been "why do people drink coffee." What matters is that the question arrives with no dataset, no labels, and no loss function. **The problem has to be constructed before it can be solved.**

---

## 2. The objective

Three layers, from surface to actual:

| Layer | Objective |
|---|---|
| **Stated** | Rank three explanations for LLM-assisted coding by weight of documented evidence |
| **Mechanical** | Build the *token / categorical* output head, having built the *tensor / regression* head yesterday |
| **Actual** | Learn that a classifier is score → normalize → distribution, and that every design choice inside that chain has to be defended |

---

## 3. Mentor's notes, transcribed

### Page 1

```
Input / Output Primitives

  → Tensor              R₊^(n₁ × n₂ × … × n_x)
    (Regression)

  → Token               { 1, 2, 3, ….., N }
    (Categorical)

  ( ● ) ──→ [ 0 ]        one-hot / probability vector:
            [ 1 ]        how a token is physically represented

   S₃                  S₂                  S₁
┌─────────────┐  ┌──────────────┐  ┌──────────────┐
│ You want to │  │ You're lazy  │  │ Don't know   │
│ save time   │  │ (good)       │  │ how to code  │
└─────────────┘  └──────────────┘  └──────────────┘
       ↖ P₃            ↑ P₂             ↗ P₁
             ⟨ Use of LLM for coding ⟩

S₀ → Sᵢ        i = 1, 2, 3

             ☁ General Person ☁
```

### Page 2

```
┌──────────────────────────┬────────────────┬────────────┐
│ Find reason for affinity │ Affinity Score │ References │
│                          │      > 0       │            │
├──────────────────────────┼────────────────┼────────────┤
│ According to survey …    │                │            │
└──────────────────────────┴────────────────┴────────────┘

Ψ ( S₀ → Sᵢ )  =  [   ]   → vector
       ↓
Φᵢ = sum ( Ψ(S₀ → Sᵢ) )
       ↓
┌──────────┬────┐
│ S₀ → S₁  │ Φ₁ │
│ S₀ → S₂  │ Φ₂ │
│ S₀ → S₃  │ Φ₃ │
└──────────┴────┘
       ↓
        e^Φᵢ
Pᵢ = ───────────
      Σⱼ₌₁³ e^Φⱼ
```

Also on the board: `LLM (search)` — the instruction to use an LLM with web search as the literature-review instrument.

**Mid-task correction from mentor:** the data *and* the affinity scores both come from the LLM, as **three separate tables** (one per Sᵢ), not one shared table scored against all three reasons.

**Framing given verbally:** *"the point is that it's modelling"* — prior distribution/classification vs posterior distribution/classification.

---

## 4. Input/output primitives — the frame everything hangs on

This is the part the mentor said to remember. It is the reason the rest of the page exists.

**Every machine learning model, without exception, has an output that is one of two things.**

### Primitive 1 — Tensor (regression)

```
R₊^(n₁ × n₂ × … × n_x)
```

- Read it as: rank-*x* tensor of non-negative reals, with `n₁, n₂, …` the size along each axis.
- Number of indices = rank. Scalar = rank 0. Vector = rank 1. Matrix = rank 2. RGB image = rank 3. Batch of images = rank 4.
- The `₊` subscript is deliberate — this branch stays in non-negative reals, which lines up with the `Affinity Score > 0` constraint later.
- **Continuous, ordered, metric.** 3.7 is genuinely closer to 3.8 than to 9.2. Distance means something.
- Because distance means something, **MSE works** — the loss can use the geometry of the space.

### Primitive 2 — Token (categorical)

```
{ 1, 2, 3, …, N }
```

- Same-looking integers, completely different space.
- **No order, no metric, no midpoint.** Class 3 is not "closer" to class 4 than to class 9. The integers are names, not quantities.
- Consequences that follow directly from that:
  - MSE is meaningless on class labels — it would claim class 3 is a near-miss for class 4.
  - Labels must be **one-hot encoded** — that's the `[0, 1]` column vector on the mentor's page. It's the bridge: a token becomes a tensor.
  - The output layer must emit a **distribution over N**, not a number.
  - The loss must be **cross-entropy**, which measures distance between distributions, not between numbers.

### The two heads, side by side

| | Tensor branch (yesterday) | Token branch (today) |
|---|---|---|
| Output space | ℝ^d, continuous | {1…N}, categorical |
| Output activation | identity / linear | **softmax** |
| Output shape | d unconstrained numbers | N non-negative numbers summing to 1 |
| Loss | MSE / MAE | cross-entropy / NLL |
| Gradient at output | `ŷ − y` | `p̂ − y_onehot` |
| Output reads as | a magnitude | a belief |

**The row that matters:** the output-layer gradient has the *identical algebraic form* in both cases. `softmax + cross-entropy` differentiates to `p − y`, exactly like `identity + MSE` differentiates to `ŷ − y`.

That is not a coincidence. Both are the canonical link function for their exponential-family distribution — Gaussian for regression, Categorical for classification. One framework (generalized linear models), two instances. **Yesterday and today are the same machine with a different socket on the end.**

---

## 5. The pipeline

```
S₀  ──pair with──▶  Sᵢ  ──Ψ──▶  vector  ──sum──▶  Φᵢ  ──softmax──▶  Pᵢ
```

Shape journey: `pair → vector (k numbers) → scalar (1 number) → probability`.

### The symbols, in plain words

| Symbol | Plain words | In code |
|---|---|---|
| `S₀` | the general person / source state | a label |
| `S₁, S₂, S₃` | the three candidate reasons | three groups |
| `S₀ → Sᵢ` | one ordered pair | one group of rows |
| `Ψ(S₀ → Sᵢ)` | the evidence vector — one score per study found | a column / array of 10 |
| `Φᵢ` | one number: the total evidence for reason i | `psi[i].sum()` |
| `Pᵢ` | the probability of reason i | `softmax(phi)[i]` |

### The courtroom analogy that made it click

Three suspects. A pile of evidence. Each piece of evidence awards points to a suspect. Ψ is one suspect's list of awarded points. Φ is their total. Softmax turns three totals into "how likely is each suspect."

---

## 6. What was actually built

### 6.1 Environment

```
pip install numpy pandas matplotlib scipy jupyter
```

### 6.2 The data

Three LLM-generated tables (one per state), 10 rows each, each row = one *reason for affinity* + a 0–100 *affinity score* + *references*. Merged into a single 30-row file:

| Column | Meaning |
|---|---|
| `state` | S1 / S2 / S3 |
| `reason_for_affinity` | the finding, verbatim |
| `affinity_score` | 0–100 |
| `references` | source URLs |

### 6.3 Ψ, Φ, P

```python
import pandas as pd
import numpy as np

df = pd.read_csv("affinity_evidence_30.csv")
df["affinity_norm"] = df["affinity_score"] / 100     # 85 -> 0.85

# Ψ(S₀ → Sᵢ) : one vector per state
psi = {s: g["affinity_norm"].to_numpy() for s, g in df.groupby("state")}

# Φᵢ = sum(Ψ(S₀ → Sᵢ))
phi = np.array([psi["S1"].sum(), psi["S2"].sum(), psi["S3"].sum()])

# Pᵢ = e^Φᵢ / Σⱼ e^Φⱼ   — written literally, as in the notes
numerators = [np.exp(phi[i]) for i in range(3)]
denominator = sum(np.exp(phi[j]) for j in range(3))
P = np.array([numerators[i] / denominator for i in range(3)])
```

### 6.4 Results

**Ψ vectors (raw, 0–100):**

```
Ψ(S₀→S₁) = [85 90 80 78 75 70 65 60 55 50]
Ψ(S₀→S₂) = [82 78 75 68 65 60 58 50 48 45]
Ψ(S₀→S₃) = [92 88 85 84 83 80 75 74 65 48]
```

**Φ and P:**

| Transition | Φ (raw) | P (raw) | Φ (proportions) | P (proportions) |
|---|---|---|---|---|
| S₀ → S₁ · don't know how to code | 708 | 0.00% | 7.08 | **29.51%** |
| S₀ → S₂ · lazy (good) | 629 | 0.00% | 6.29 | **13.39%** |
| S₀ → S₃ · want to save time | 774 | 100.00% | 7.74 | **57.10%** |

**Final answer:** S₃ (57.1%) > S₁ (29.5%) > S₂ (13.4%).

**The claim that needs no assumptions:** the *ranking* S₃ > S₁ > S₂ holds at every temperature, including the degenerate raw one. Softmax is monotone — it can stretch gaps but never reorder classes. The ranking is a fact about the evidence. The percentages are a fact about the evidence *plus* the units chosen.

### 6.5 Visuals produced

1. Ψ — the three affinity vectors as line plots (10 points each)
2. Φ — bar chart of the three sums
3. P — bar chart of the three probabilities
4. Stacked bar showing each Φ as a stack of its 10 scores
5. Pie chart of P
6. Transition diagram: S₀ in a circle, three labelled boxes, probability on each arrow

---

## 7. The pause moments

These are the points where something broke, surprised, or reframed. They are the actual content of the day.

---

### Pause 1 — `axis=0` vs `axis=1`

**What happened:** summing a `(4, 3)` matrix, unsure which axis.

**The rule:** `axis` names the dimension you **destroy**, not the one you keep.
- `axis=0` destroys the rows → `(3,)` → one total per reason ✓
- `axis=1` destroys the columns → `(4,)` → one total per finding ✗

**The reliable trick:** *look at the shape you want.* Three numbers wanted → only one axis produces three.

**Future use:** this is the single most common silent bug in numpy. It doesn't error — it returns the wrong answer confidently. Print `.shape` before and after any reduction. Applies to every `sum`, `mean`, `max`, `argmax`, `softmax`, and every batch dimension in every neural network forever.

---

### Pause 2 — softmax ignores shifts but not scales

**What happened:**

```python
softmax(phi + 100)   # identical to softmax(phi)
softmax(phi * 2)     # completely different
```

**Why:** adding a constant multiplies every term by `e^c`, top and bottom, and it cancels. Multiplying does not cancel — it stretches the gaps.

```
softmax(Φ + c) = softmax(Φ)        for any c
softmax(Φ / T) ≠ softmax(Φ)        unless T = 1
```

**Two consequences discovered later:**
1. Shift-invariance is what makes the `− max` stabilization trick legal.
2. Scale-sensitivity is what made the whole thing blow up in Pause 4. It is also **temperature** — the same knob behind LLM sampling temperature.

**Future use:** temperature in sampling, distillation (soft targets at high T), calibration, contrastive learning temperature (τ in CLIP / InfoNCE), attention scaling by `1/√d_k` — that `√d_k` divisor in transformers *is* a temperature, chosen to stop dot products growing with dimension and saturating the softmax.

---

### Pause 3 — the overflow

```python
np.exp(np.array([1000., 1001., 1002.]))   # inf inf inf
```

**Why:** float64 tops out around `e^709`. Beyond that, `inf`, and `inf/inf = nan`.

**The fix, which is in every real framework:**

```python
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())      # legal because of Pause 2
    return e / e.sum()
```

**Future use:** the log-sum-exp trick. Appears in cross-entropy loss, HMM forward algorithm, variational inference, mixture models, beam search scoring — anywhere probabilities are multiplied and you must work in log space. `torch.logsumexp` and `scipy.special.logsumexp` exist for exactly this.

---

### Pause 4 — the model became certain on a 9% difference

**What happened:** applying the formula literally to the raw 0–100 scores:

```
Φ = [708, 629, 774]   →   P = [2.17e-29, 1.06e-63, 1.0]
```

The model claimed ~100% certainty. The evidence behind it: S₃ scored 774, S₁ scored 708 — a 9% difference.

**Why:** softmax reads **gaps**, and turns each gap into a factor of e.

```
gap 66  → ratio e⁶⁶  ≈ 4.6 × 10²⁸
gap 145 → ratio e¹⁴⁵ ≈ 9.4 × 10⁶²
```

**Saturation reference table — worth memorizing:**

| logit gap | probability ratio | P of leader (2 classes) |
|---|---|---|
| 0 | 1× | 50% |
| 1 | 2.7× | 73% |
| 2 | 7.4× | 88% |
| 5 | 148× | 99.3% |
| 10 | 22,000× | 99.995% |
| 20 | 4.9 × 10⁸ | ~100% |
| 66 | 4.6 × 10²⁸ | 100.0000…% |

**Anything past a gap of about 10 is, to softmax, indistinguishable from infinity.**

**The deeper realization:** softmax **has units**. It assumes its input is already in log-odds, where one unit = one factor of e. Feeding it 0–100 scores was like measuring in millimetres and handing the number to a function expecting metres. The function isn't broken; the units were.

**Future use:** this is why trained network logits naturally live in roughly −10…+10 — the network learns weights that put them on that scale. When a model is overconfident, the first diagnostic is *what scale are my logits on?* Temperature scaling (dividing logits by a fitted T) is the standard post-hoc calibration method, and this is the reason it works.

---

### Pause 5 — the scale was chosen by nobody

**What happened:**

```python
softmax(phi * 1)      # [0.00, 0.00, 1.00]
softmax(phi * 0.1)    # [0.0014, 0.0000, 0.9986]
softmax(phi * 0.01)   # [0.2951, 0.1339, 0.5710]
```

**Identical relative evidence, three completely different answers.** The only variable was whether the LLM happened to write scores out of 100, 10, or 1.

**The resolution:** "out of 100" *is* the unit. A score of 85 out of 100 is 0.85. Converting is not tuning — it's the same operation as writing 85% as 0.85 before doing arithmetic. That corresponds to T = 100, and it's the one choice where the units are honest rather than arbitrary.

**Future use:** always ask *what are the units of the thing I'm exponentiating?* Feature scaling, normalization layers, and the `1/√d_k` in attention are all answers to that question. A hyperparameter you didn't choose is still a hyperparameter — it just got chosen by accident.

---

### Pause 6 — why not just take the share?

**The instinct:** `Φᵢ / ΣΦ`, the way percentages work in daily life.

```
share:   33.5%, 29.8%, 36.7%    →  "roughly tied"
softmax: 29.5%, 13.4%, 57.1%    →  "time-saving dominates"
```

**Same data, different question.**

- **Share** asks: *how big is my number relative to the total?* → cares about **ratios**
- **Softmax** asks: *how far ahead of the others am I?* → cares about **gaps**

Because all three Φ sit around 7, they share a big common base. Share counts that base and it drowns out the differences. Softmax throws the base away — only the surplus above the leader decides anything.

**They are blind to exactly opposite things:**

| | add 100 | multiply by 10 |
|---|---|---|
| share | answer changes | answer unchanged |
| softmax | answer unchanged | answer changes |

**When each is right:**

| Use share when | Use softmax when |
|---|---|
| the total is a real, physical pool being divided (votes, budget, market share) | scores are relative and the total means nothing |
| scores are guaranteed non-negative | scores may be negative |
| no learning involved | you need gradients |

**Why the mentor wants softmax:** share breaks on negative scores, and it has no clean derivative for training. `softmax + cross-entropy` differentiates to `p − y`. Every classifier in machine learning ends in softmax, not because share is wrong, but because softmax is the one that *trains*.

**For this task specifically:** Φ's total of 21.11 isn't a real pool. There is no bag of "21.11 affinity" being split three ways — there are three separate evidence piles that were never competing for a fixed total. Share is the wrong tool because the total is fictional.

---

### Pause 7 — `sum` is a dot product with ones

`Φᵢ = sum(Ψ)` is exactly:

```
Φᵢ = 1ᵀ · Ψ(S₀ → Sᵢ)
```

Every study is weighted **exactly 1**. A 90,000-respondent survey and a 30-person classroom study count the same.

Generalize by one symbol:

```
Φᵢ = wᵀ · Ψ(S₀ → Sᵢ)
```

**The moment `w` becomes learnable instead of fixed at 1, this diagram is a trained linear classifier.** Nothing else changes. The forward pass is already complete.

**Future use:** this is the definition of a linear layer. Every `nn.Linear`, every attention score, every logit in every network is `wᵀx + b`. The whole exercise was a forward pass through one layer with frozen unit weights.

---

### Pause 8 — Bayes was already there

**Mentor's framing:** prior vs posterior.

- **Prior** = belief before evidence. Here: ⅓, ⅓, ⅓ (three reasons, no information).
- **Posterior** = belief after evidence. Here: 29.5%, 13.4%, 57.1%.

```
posterior ∝ prior × likelihood
P(Sᵢ | evidence) ∝ P(Sᵢ) × e^Φᵢ
```

The prior is uniform, so it's a constant, so it cancels in the normalization, leaving:

```
P(Sᵢ | evidence) = e^Φᵢ / Σⱼ e^Φⱼ
```

**Which is exactly the mentor's formula.** The task computed a Bayesian posterior with a uniform prior without ever mentioning Bayes.

**Dictionary:**

| Symbol on the page | Bayesian name |
|---|---|
| Φᵢ | log-likelihood |
| e^Φᵢ | likelihood |
| Σⱼ e^Φⱼ | evidence / normalizing constant / partition function |
| Pᵢ | posterior |

**Using a non-uniform prior takes one line** — add the log of the prior to the score:

```python
prior = np.array([0.20, 0.30, 0.50])   # belief before evidence
P_post = softmax(phi + np.log(prior))
```

Also: `Φᵢ = sum(Ψ)` — a sum of independent evidence contributions — is precisely the shape of **Naive Bayes**, where `log posterior = log prior + Σ log likelihoods`. The notes were writing Naive Bayes the whole time.

**Future use:** class-imbalance correction by adjusting logits with `log(prior)`, label smoothing, MAP vs MLE estimation, and the general habit of asking *what am I assuming before the data arrives?*

---

### Pause 9 — the mentor's correction reshaped the data model

**Original assumption:** one shared table of findings, each finding scored against all three reasons → three aligned column-vectors of a common matrix.

**Mentor's actual design:** three independent tables, one per state. Row 1 of S₁'s table has no counterpart in S₃'s.

**Why the mentor's version is fine:** Ψ is only ever *summed*. Coordinates are never compared across states. So alignment isn't required — and the vectors don't even need the same length.

**But three new problems appear:**

1. **Length bias.** `sum` rewards whichever list is longer. If one state got 15 rows and another got 6, the longer list wins on volume alone — measuring *how much the LLM wrote*, not how strong the evidence is. Mitigation: fix n per state (10 here), or use `mean`.
2. **Double counting.** Several sources appear in both the S₁ and S₂ tables. One study inflates two Φ values at once, and softmax then treats them as independent.
3. **Direction mismatch.** S₃'s rows are about *motivation* (time-saving → LLM use). S₁'s and S₂'s rows are largely about *consequence* (LLM use → skill loss). Opposite causal arrows being summed and compared. The word *affinity* (association, not causation) may resolve this — but then Pᵢ means "share of documented association", not "probability this is the reason".

**Future use:** whenever features come from different generators, ask whether they're on the same scale, whether they're independent, and whether they measure the same *kind* of thing. Data leakage and feature correlation are the same failure in a different costume.

---

## 8. What this exercise actually is, in ML terms

The little diagram is simultaneously six things worth being able to name:

1. **Softmax classifier** — the last layer of every classification network.
2. **Multinomial logistic regression / log-linear model** — `P(i) ∝ exp(wᵀΨ(x, i))` with w = 1. Also the maximum-entropy model: among all distributions matching the observed evidence, softmax-of-linear assumes the least beyond what the data says.
3. **Energy-based model / Boltzmann distribution** — set `E = −Φ`, then `P = e^(−E/T)/Z`. Statistical mechanics, verbatim. The denominator is literally the partition function.
4. **Dual-encoder retrieval** — if Ψ becomes `e(S₀)·e(Sᵢ)`, this is CLIP, DPR, and every recommender system. "Affinity score" is the standard recsys term.
5. **Attention** — query = S₀, keys = S₁/S₂/S₃, score → softmax. One attention head with three keys and a hand-written scoring function.
6. **Bradley–Terry / Plackett–Luce choice model** — the same formula used for pairwise preference and ranking, including RLHF reward models and McFadden's discrete-choice economics.

Softmax-over-scores is *the* canonical route from unnormalized affinity to a distribution. That's why it shows up in all six.

---

## 9. Open questions to raise with the mentor

1. **Percentages or proportions?** 85 or 0.85 into Ψ. Changes P from `[0,0,1]` to `[0.295, 0.134, 0.571]`. My call was proportions, since the scores are explicitly "out of 100".
2. **Sum or mean for Φ?** With 10 rows each it's a factor of 10 — another temperature in disguise. `mean` would make Φ independent of how many rows the LLM writes.
3. **Direction:** S₃'s evidence is motivational, S₁/S₂'s is consequential. Is this a causal model or an associational one?
4. **Mutual exclusivity:** softmax forces the three reasons to compete for a fixed 100%. But someone can want to save time *and* be lazy — S₂ and S₃ overlap heavily. Independent sigmoids (multi-label) would be more honest unless the question is explicitly "what is the *primary* reason".
5. **Exhaustiveness:** there is no S₄ = "other". The search surfaced reasons that fit none of the three — cognitive-load reduction, upskilling, employer mandate, search-substitution. P is therefore conditional on the reason being one of the three.

---

## 10. Reusable snippets

```python
# stable softmax
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

# temperature
P = softmax(phi / T)          # small T = confident, large T = uniform

# non-uniform prior
P = softmax(phi + np.log(prior))

# share, for comparison
P_share = phi / phi.sum()

# always sanity-check
assert np.isclose(P.sum(), 1.0)
print(P.shape)
```

---

## 11. Carry forward

- **Every model output is a tensor or a token.** Identify which before anything else — it determines the head, the activation, and the loss.
- **A classifier is a scoring function plus a normalizer.**
- **Softmax reads gaps, not values, and assumes those gaps are log-odds.** Check the scale of whatever is being exponentiated.
- **Shift-invariant, scale-sensitive.** One fact explains the stability trick, temperature, calibration, and the `1/√d_k` in attention.
- **`sum` = dot product with ones = a linear layer with frozen weights.** Learning is one symbol away.
- **A uniform prior is still a prior.** Know what you assume before the data arrives.
- **Ranking is robust; percentages are a choice.** Report both, and say which is which.
- **Print `.shape`.** Always.

---

## 12. Next

Reintroduce learning: replace `Φᵢ = 1ᵀΨ` with `Φᵢ = wᵀΨ`, take a survey's reported percentages as the target distribution, and fit `w` by minimizing `KL(P_target ‖ P_model)`. That closes the loop and turns this from a specified model into a trained one.
