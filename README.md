# KAVI — Knowledge Distillation + Enhanced Subdomain Adaptation with Graph Convolutional Networks

> A resource-efficient deep learning framework for rolling-element bearing fault
> diagnosis under **changing working conditions**. KAVI distills a powerful
> GCN teacher into a tiny CNN student — achieving **>99% model compression** with
> almost no accuracy loss, while staying robust to **domain shift** and **noisy
> labels**.

📄 **Paper:** *Knowledge distillation and enhanced subdomain adaptation using
graph convolutional network for resource-constrained fault diagnosis*
*Knowledge-Based Systems* **329** (2025) 114251 · [doi:10.1016/j.knosys.2025.114251](https://doi.org/10.1016/j.knosys.2025.114251)

👥 Mohammadreza Kavianpour, Parisa Kavianpour, Amin Ramezani, Mohammad T. H. Beheshti

---

## TL;DR

Powerful fault-diagnosis models are usually too heavy for the edge devices where
they actually need to run, and they degrade when the machine's operating
condition changes or when training labels are noisy. **KAVI** addresses all three
at once:

1. **A GCN teacher with ARMA filters** learns rich *structural* features from
   vibration signals — modeling relationships between signal segments as a graph,
   with flexible Autoregressive-Moving-Average graph filters that avoid the
   over-smoothing and cost of standard spectral/Chebyshev filters.
2. **ELMMSD** (Enhanced Local Maximum Mean *Square* Discrepancy) aligns
   subdomains using *both mean and variance* in the RKHS, and folds in **label
   smoothing** so noisy source labels don't wreck the alignment.
3. **Progressive knowledge distillation** transfers the adapted teacher's
   knowledge into a lightweight CNN student in a single end-to-end process —
   first letting the teacher become an expert on the target domain, then handing
   that knowledge down, which prevents negative transfer.

The result is a student model that is **~99.67% smaller** than the teacher yet
still hits **~97–98% accuracy** across cross-condition transfer tasks on the
**CWRU** and **JNU** benchmarks.

> ⚠️ **Status — documentation & resources only.** This repository currently hosts
> the method overview, problem framing, figures, and dataset pointers. The
> training code is not yet public. See [Roadmap](#roadmap).

---

## The framework

![KAVI framework](assets/kavi_framework.png)

*The three modules. **Top:** a GCN teacher (with ARMA-filter graph convolutions)
processes source `Ds` and target `Dt`, aligned by ELMMSD across two FC layers
plus a smoothed classification loss → `L_SDA`. **Bottom:** a compact CNN student.
**Right:** the student is trained against the teacher's softened outputs on both
source and target via the KD losses `L_KD^S` and `L_KD^T`.*

A detailed walkthrough of each module lives in [`docs/method.md`](docs/method.md).

---

## Why this is hard — three coupled challenges

| Challenge | What goes wrong | How KAVI responds |
|---|---|---|
| **Resource constraints** | Accurate DL models are too large/slow for edge or FPGA deployment. | **Progressive KD** compresses a GCN teacher into a 2-layer CNN student — >99% smaller. |
| **Domain shift** | Models trained at one load/speed degrade at another; MMD/CORAL only match means or covariances. | **ELMMSD** matches mean *and* variance in the RKHS and aligns *subdomains* per class. |
| **Noisy / uncertain labels** | Cross-entropy on noisy labels corrupts the discrepancy estimate and causes negative transfer. | **Label smoothing** softens hard labels, curbing overconfidence. |

Full discussion in [`docs/challenges.md`](docs/challenges.md).

---

## Two key ideas

### ARMA-GCN teacher

Standard graph filters (Chebyshev, polynomial) are inflexible, prone to
over-smoothing, and expensive at higher orders. KAVI's teacher uses **ARMA graph
filters**, which provide flexible frequency responses, transfer better across
graphs with different structures, and are less noise-sensitive — yielding the
geometric, inter-segment features that a signal-by-signal CNN would miss.

### ELMMSD — enhanced local MMSD with label smoothing

`ELMMSD = LMMD + MMSD + label smoothing`. It keeps LMMD's per-class (subdomain)
alignment, upgrades the discrepancy to the **square** form (mean *and* variance,
via a tensor-product kernel), uses **multiple Gaussian kernels** to capture both
low- and high-order moments, and replaces hard one-hot source labels with
**smoothed** ones so the alignment stays reliable under label noise. The net
effect is tighter clustering of similar faults and wider separation of
dissimilar ones.

---

## Headline results

### Near-perfect diagnosis, even for the compact student

![Confusion matrix](assets/confusion_matrix.png)

*Confusion matrices on task A3→A2 (CWRU, 10 health states). Both the student
(left) and teacher (right) classify essentially every class correctly — the
lowest per-class accuracy is 99.3%.*

### Tighter domain alignment than the baselines

![Domain distance](assets/domain_distance.png)

*A-distance (global) and Aₗ-distance (subdomain) on task J3→J1 — lower is better.
KAVI/ELMMSD yields the smallest gaps, beating DANN, LMMD, and MMSD.*

### The numbers

- **Compression:** the 128-node ARMA student runs at **32.83M FLOPs / 0.028 MB**
  vs. the teacher's **59.05M FLOPs / 0.92 MB** — a **~99.67% size reduction** —
  while still scoring **97.76%** on A1→A3.
- **Accuracy & stability:** KAVI posts the highest mean accuracy *and* the lowest
  standard deviation across all CWRU/JNU tasks (e.g. teacher **99.82%** on
  A1→A3), beating MMSD, LMMD, and DANN.
- **ARMA vs. other backbones:** KAVI tops CNN, GAT, MRFGCN, MGCN, and TAGCN
  (e.g. **+0.55%** over the runner-up TAGCN on A1→A4).
- **Label smoothing:** consistently lifts teacher accuracy (e.g. A1→A4 from
  99.18% → 99.67%).

See [`docs/method.md`](docs/method.md) for the full training setup.

---

## Datasets

Evaluated on two public benchmarks under **cross-working-condition** transfer.
**No data is redistributed here** — see [`docs/datasets.md`](docs/datasets.md).

| Dataset | Varying factor | Sampling | Setup |
|---|---|---|---|
| **CWRU** | Motor load (0–3 hp → A1–A4) | 12 kHz | 10 health states, 12 transfer tasks |
| **JNU** | Speed (600/800/1000 rpm → J1–J3) | 50 kHz | 4 health states, 6 transfer tasks |

---

## Repository contents

```
.
├── README.md               # you are here
├── assets/                 # figures extracted from the paper
├── docs/
│   ├── method.md           # ARMA-GCN, ELMMSD, progressive KD, training setup
│   ├── challenges.md       # the three coupled challenges, in depth
│   └── datasets.md         # CWRU & JNU + cross-condition task design
├── CITATION.cff            # machine-readable citation
└── LICENSE                 # docs/figures license
```

---

## Roadmap

- [x] Method overview, problem framing, and figures
- [x] Dataset documentation and transfer-task design
- [ ] Reference implementation (PyTorch) of teacher, student, and ELMMSD
- [ ] ARMA-GCN backbone + graph generation layer
- [ ] Reproduction scripts for CWRU / JNU experiments
- [ ] Pre-trained lightweight student checkpoints

---

## Citation

If you find this work useful, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{kavianpour2025kavi,
  title   = {Knowledge distillation and enhanced subdomain adaptation using
             graph convolutional network for resource-constrained fault diagnosis},
  author  = {Kavianpour, Mohammadreza and Kavianpour, Parisa and
             Ramezani, Amin and Beheshti, Mohammad T. H.},
  journal = {Knowledge-Based Systems},
  volume  = {329},
  pages   = {114251},
  year    = {2025},
  doi     = {10.1016/j.knosys.2025.114251}
}
```

---

## License & figures

Text and documentation in this repository are released under the terms in
[`LICENSE`](LICENSE). The figures in `assets/` are reproduced from the published
article (© 2025 Elsevier B.V.) and are included here solely to document and
explain the authors' own work; all rights remain with the copyright holder.
