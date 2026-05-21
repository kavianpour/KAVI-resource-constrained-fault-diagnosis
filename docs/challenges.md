# The three coupled challenges

Deploying deep-learning fault diagnosis in real industry runs into three
problems at once. Most methods tackle one and ignore the others; KAVI is built to
solve them together in a single end-to-end framework.

---

## 1. Computational complexity / resource constraints

High-accuracy DL models — especially graph networks — are large and slow, which
makes them impractical on the edge devices and embedded hardware (even FPGAs)
where diagnosis actually has to run. Striking a good accuracy–efficiency balance
is essential for real deployment.

**Common compression tools** include quantization, low-rank approximation,
network pruning, and **knowledge distillation (KD)**. KD is attractive because it
transfers knowledge from a strong teacher to a small student — but traditional KD
suffers from a **capacity gap** between teacher and student that can hinder
transfer in complex scenarios.

**KAVI's response:**
[Progressive KD](method.md#4-module-3--progressive-knowledge-distillation)
distills an adapted GCN teacher into a 2-layer CNN student, reaching **>99%**
size reduction with negligible accuracy loss.

---

## 2. Domain shift (changing working conditions)

A model trained under one operating condition (load, speed) degrades when the
condition changes, because the training (source) and operational (target)
distributions differ.

**Why standard alignment falls short:**

- **MMD / CORAL** align only mean statistics or covariances, so they miss the
  full distributional shape of high-dimensional vibration signals.
- They depend heavily on **high-quality labels**.
- They typically align the **global** distribution and **ignore subdomains** —
  i.e. they don't align class-by-class.
- They neglect **variance**, limiting robustness.

**LMMD** adds subdomain (per-class) alignment, but still struggles with
high-dimensional complexity and needs clean labels.

**KAVI's response:**
[ELMMSD](method.md#3-module-2--subdomain-adaptation-with-elmmsd) aligns
**both marginal and conditional** distributions, matches **mean *and* variance**
in the RKHS via a square (tensor-product) discrepancy, and uses an
[ARMA-GCN](method.md#2-module-1--teacher-and-student-models) backbone to extract
transferable geometric features.

---

## 3. Noisy / uncertain labels

Subdomain methods like LMMD rely on accurate class labels; when source labels are
noisy or uncertain, cross-entropy optimizes toward the wrong targets and the
discrepancy distance is computed inaccurately. This weakens generalization and
invites **domain drift and negative transfer**.

**KAVI's response:** **label smoothing** converts hard one-hot labels into a
softer distribution (`S(y) = (1−ε)·y + ε/n_c`). This reduces overconfidence,
sharpens decision boundaries between closely related fault types, and keeps the
ELMMSD alignment reliable under label noise. In the ablation, label smoothing
consistently raises teacher accuracy across every transfer task.

---

## Why an *integrated* solution is needed

In prior work these threads stay separate:

- DA/SDA methods overlook computational constraints and GCN structure, and lean
  on mean-only statistics and clean labels.
- GCN methods improve features but rarely address deployment cost or label noise.
- KD methods compress models but don't fully handle subdomain adaptation;
  compressing *before* adaptation hurts generalization, while adapting *before*
  compressing is hard because unsupervised KD depends on labeled target data.

KAVI unifies all three — ARMA-GCN features, ELMMSD subdomain alignment with label
smoothing, and progressive KD — into one optimization process, so the
interconnected problems of complexity, domain shift, and label noise are solved
**simultaneously**.
