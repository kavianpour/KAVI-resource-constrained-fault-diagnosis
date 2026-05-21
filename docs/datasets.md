# Datasets

KAVI is evaluated on two public bearing-vibration benchmarks under
**cross-working-condition** transfer. This repository does **not** redistribute
either dataset — use the official sources.

---

## CWRU (Case Western Reserve University)

Vibration from a **drive-end sensor** under four motor loads.

| Property | Value |
|---|---|
| Sampling rate | 12 kHz |
| Loads (domains) | 0 hp (A1), 1 hp (A2), 2 hp (A3), 3 hp (A4) |
| Health states | 10 — healthy + {ORF, IRF, BF} × 3 severities (0.007, 0.014, 0.021 in.) |
| Per class | 1000 samples × 1024 points (overlapping segmentation) |
| Transfer tasks | 12 (every ordered load pair, e.g. A1→A2) |

🔗 Official source: the CWRU Bearing Data Center.

---

## JNU (Jiangnan University)

Vibration recorded with faults induced by wire-cutting, across three speeds.

| Property | Value |
|---|---|
| Sampling rate | 50 kHz (30-second recordings) |
| Speeds (domains) | 600 rpm (J1), 800 rpm (J2), 1000 rpm (J3) |
| Health states | 4 |
| Transfer tasks | 6 (every ordered speed pair, e.g. J1→J2) |

---

## Cross-condition transfer-task design

Each task transfers a model from a **source** condition to a **target**
condition with the *same* class set but a different load or speed — e.g.
**A1→A4** means "train on 0 hp, adapt to 3 hp," and **J1→J2** means "train on
600 rpm, adapt to 800 rpm." Source labels are available; target data is
**unlabeled** during adaptation. This is the **closed-set** setting (source and
target share identical classes), with the difficulty coming from the
distribution gap between operating conditions.

---

## Preprocessing

Signals are segmented to fixed-length windows (1024 points on CWRU) using
overlapping segmentation, then fed to the teacher's graph-generation layer and
the student's 1-D CNN. See [`method.md`](method.md) for the graph construction
and model details.
