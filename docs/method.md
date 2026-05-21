# Method — KAVI in detail

This document expands on the KAVI framework: the teacher/student models, the
ELMMSD subdomain-adaptation metric, and the progressive knowledge-distillation
schedule. It mirrors the structure of the paper's Section 3.

![KAVI framework](../assets/kavi_framework.png)

---

## 1. Setting

We have a labeled **source domain** `Ds = {(x_s,i, y_s,i)}` and an unlabeled
**target domain** `Dt = {x_t,j}`, sharing the **same `n_c` classes** but drawn
from different distributions (`ps ≠ pt`). The domain shift here comes from
**changing working conditions** — different motor loads (CWRU) or rotational
speeds (JNU). The goal is a classifier that transfers across conditions *and* is
small enough to deploy on resource-constrained hardware.

---

## 2. Module 1 — Teacher and Student models

| Model | Layers | Notes |
|---|---|---|
| **Teacher (GCN)** | GGL → ARMA1×3 (128) → FC1 (256) → FC2 (128) → FC3 | rich structural features |
| **Student (CNN)** | Conv1 (3/2/16) → Conv2 (3/2/32, GAP) → FC4 (128) → FC5 | lightweight, deployable |

**Graph generation.** Each mini-batch is turned into an *instance graph* by a
Graph Generation Layer: the adjacency matrix is `A = normalize(X·Xᵀ)`, then
sparsified by keeping the **Top-K** entries per row (K = 2) to cut cost.

**ARMA graph filter.** Spectral graph filters are global and expensive. The
**ARMA** filter is approximated recursively (a first-order `ARMA1` unit
`X̄^(t+1) = pF·X̄^(t) + qX`, with higher orders built by stacking) so it
localizes filtering, adapts to varied graph structures, and stays cheap. Three
stacked ARMA1 layers (each + ReLU + BN) feed three FC layers. A **3rd-order**
ARMA filter is used in the experiments.

> **Why GCN at all?** Treating signal segments / sensors as graph nodes lets the
> model learn inter-component correlations a per-signal CNN ignores. In the
> ablation, every GCN backbone beats the CNN teacher, and ARMA beats GAT,
> MRFGCN, MGCN, and TAGCN.

---

## 3. Module 2 — Subdomain adaptation with ELMMSD

Classic **MMD** matches only means; **CORAL** matches covariances assuming
linearity; **LMMD** adds per-class (subdomain) alignment but needs clean labels.
**ELMMSD** combines the best of these and fixes the label-noise weakness:

- **Square discrepancy (MMSD).** Uses the tensor product of the kernel map with
  itself, so the statistic responds to **mean *and* variance** while keeping
  MMD's operating behavior and staying computationally efficient.
- **Local / subdomain alignment (from LMMD).** Discrepancy is computed
  **per class** using class weights: smoothed source labels on the source side,
  and teacher softmax **pseudo-label** probabilities `p(y=c | x_t)` on the
  unlabeled target side.
- **Multi-kernel.** A linear combination of Gaussian kernels
  (`{0.001, 0.01, 1, 10, 100}`) captures both low- and high-order moments.
- **Label smoothing (LS).** Hard one-hot source labels are softened to
  `S(y) = (1−ε)·y + ε/n_c`, preventing overconfidence and protecting the
  discrepancy estimate from noisy labels.

ELMMSD is applied on **two FC layers** (FC1, FC2) and summed. The subdomain loss
combines it with the smoothed cross-entropy:

```
L_SDA = L_cls  +  λ_SDA · (d̂_z1 + d̂_z2)
```

`λ_SDA` is **dynamic**: it starts at 0 (let the model learn basic fault features
first) and rises with training epochs, gradually activating the alignment.

---

## 4. Module 3 — Progressive knowledge distillation

Once the teacher is adapting well, its knowledge is distilled into the student.
KD uses a **temperature-softened softmax** `Q_i = exp(z_i/τ) / Σ exp(z_j/τ)`
(larger τ → softer) and **KL-divergence** between student and teacher outputs:

- **Target KD** `L_KD^T` — match student↔teacher on unlabeled target data.
- **Source KD** `L_KD^S` — match on labeled source data, plus a supervised
  `λ_CLS · L_CLS` term so the student also learns from real labels.

The **total loss** blends adaptation and distillation with a *progressive*
weight `λ_e`:

```
L_total = (1 − λ_e)·L_SDA  +  λ_e·(L_KD^T + L_KD^S)
```

`λ_e` grows **exponentially** from `α1` to `α2` over training
(`λ_e = α1·exp((e/n_e)·log(α2/α1))`). Early on, the optimizer focuses on
adapting the teacher (`L_SDA`); later it shifts to distillation. Because the
student always learns from an *already-adapted* teacher, **negative transfer is
avoided** — this is the core reason KAVI beats naive "SDA→KD", "KD→SDA", and
"SDA-only" orderings in the ablation.

---

## 5. Training setup

| Setting | Value |
|---|---|
| Optimizer | SGD |
| Epochs | 400 |
| Batch size | 128 |
| Initial learning rate | 0.001 |
| Temperature τ | 20 |
| Progressive λ_e | 0.1 → 0.9 (exponential) |
| λ_CLS | 0.8 |
| ARMA order | 3rd-order, 128 nodes |
| ELMMSD kernels | Gaussian, bandwidths {0.001, 0.01, 1, 10, 100} |
| Split | 70% train / 15% val / 15% test |
| Repeats | 5 (report mean ± std) |
| Framework | PyTorch |

**Node-count sweet spot.** The ARMA filter was swept over 32/64/128/256 nodes;
**128 nodes** maximized accuracy for both teacher (99.82%) and student (97.76%).
Going to 256 nodes roughly doubled FLOPs/size with **no** accuracy gain — the
bottleneck shifts to the student.

---

## 6. Evaluation

Primary metric is **classification accuracy** (mean ± std over 5 runs). Domain
alignment quality is additionally measured with two distances:

- **A-distance** `d̂_A = 2(1 − 2ζ)` — global alignment, via a linear SVM trained
  to separate source from target (`ζ` = its error).
- **Aₗ-distance** `d_L = 2·Σ_c p(c)(1 − 2ζ_c)` — per-class (subdomain) version.

Lower values mean better alignment; KAVI/ELMMSD achieves the lowest of all
compared methods (see the figure in the README).
