# LeJEPA λ sweep: first ImageNet result

**Status:** Historical pooled/additive ablation; not a paper-λ calibration

> **Superseded protocol:** The corrected per-view convex sweep has since
> completed, and the current manuscript uses `r_eff/d >= 1/3` as a one-sided
> floor rather than rejecting values above `d/2`. The recommendations below
> are retained only as the record of the August 22 pilot. Use
> `experiments/LEJEPA_VIT_PROTOCOL.md` for the active experiment.

**Date:** August 22, 2026  
**W&B project:** [LeJEPA-GOAT](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT)

Six μP ViT-Tiny runs completed successfully on ImageNet-1K. A later audit
found that the pinned Stable Pretraining wrapper pooled all views before
SIGReg and combined the terms additively. The sweep identifies a rank
transition for that historical implementation, but its numerical λ values do
not transfer to the paper/MINIMAL per-view convex objective.

| Metric | Value |
|--------|-------|
| Jobs completed | 6 / 6 |
| Optimizer steps per run | 2,000 |
| Total H100 GPU time | ~8.5 h |
| SIGReg sketches per step (M) | 1,024 |
| Projector dimension (d) | 64 |
| Target r_eff band | 21.3 – 32 (d/3 to d/2) |

---

## Bottom line

**Do not interpret or transfer λ = 0.02 as a paper λ.** In addition to its
effective rank still rising by 11.1%, it belongs to a different objective. Keep
these runs as a pooled/additive ablation and re-bracket λ under the corrected
paper loss.

---

## 1. What this experiment is doing

### LeJEPA objective

LeJEPA learns image features without labels. Its **invariance loss** makes different augmented views of the same image agree.

**SIGReg** prevents the easy solution where every image receives the same
feature. The wrapper used by these historical runs combined them as:

```
L = invariance + λ × SIGReg(concatenate all views)
```

The LeJEPA paper and `MINIMAL.md` instead use per-view SIGReg and
`(1 − λ) × invariance + λ × mean_view(SIGReg(view))`.

- Small λ emphasizes agreement and risks collapse.
- Large λ spreads features strongly, but can weaken semantic agreement.

### Why effective rank matters

The projector has **d = 64** coordinates. **Effective rank (r_eff)** estimates how many independent directions the embeddings actually use.

At the time of this historical pilot, the manuscript's working calibration
heuristic was **d/3 ≤ r_eff ≤ d/2**, or **21.3 ≤ r_eff ≤ 32** for this
setup. The active protocol has since changed to a one-sided `d/3` floor. Neither
rule comes from the original LeJEPA paper.

- Below 21.3: too few directions are active (low-rank / collapse risk).
- Above 32: SIGReg may be dominating.
- Rank must also **stop moving** before λ is accepted (≤ 5% change between final two measurements).

---

## 2. The observed transition is clear

### Effective rank during the 2,000-step pilot

| Step | λ=0.005 | λ=0.010 | λ=0.020 | λ=0.040 | λ=0.080 | λ=0.160 |
|------|---------|---------|---------|---------|---------|---------|
| 500 | 8.96 | 12.65 | 17.31 | 20.88 | 22.00 | 22.69 |
| 1,000 | 9.63 | 15.22 | 21.65 | 25.05 | 30.13 | 32.18 |
| 1,500 | 10.76 | 17.20 | 25.99 | 31.72 | 32.27 | 34.92 |
| 2,000 | 11.01 | 18.05 | 29.24 | 36.42 | 37.59 | 37.57 |

Target band at step 2,000: **21.3 – 32**.

λ controls rank monotonically in the useful part of this sweep. λ = 0.005 and
0.01 remain below the band. λ = 0.02 reaches the band. Values at or above 0.04
overshoot it. This brackets 0.01–0.02 only for the historical pooled/additive
implementation; it is not a bracket for the corrected paper objective.

### Final checkpoint diagnostics

| λ | r_eff | r_eff / d | Rank change | Trace | Online top-1 | Decision | W&B |
|---|-------|-----------|-------------|-------|--------------|----------|-----|
| 0.005 | 11.01 | 17.2% | 2.3% | 34.64 | 1.02% | Too low | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/qro3fbtf) |
| 0.010 | 18.05 | 28.2% | 4.7% | 41.78 | 0.97% | Below band | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/anididaq) |
| 0.020 | 29.24 | 45.7% | 11.1% | 43.77 | 0.90% | In band, rising | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/9ph5m6yj) |
| 0.040 | 36.42 | 56.9% | 12.9% | 42.27 | 0.83% | Above band | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/q79okm6g) |
| 0.080 | 37.59 | 58.7% | 14.1% | 42.11 | 0.73% | Above band | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/sa3p7jis) |
| 0.160 | 37.57 | 58.7% | 7.0% | 37.48 | 0.52% | Above band | [run](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT/runs/ho454n1n) |

**Notes:**

- Rank change compares the final two validation measurements. Acceptance requires ≤ 5%.
- Every run has a healthy trace; none shows zero-energy collapse.
- Online linear-probe accuracy is immature after only ~0.2 ImageNet epoch and is **not** used to choose λ.

---

## 3. The central trade-off

### Final invariance loss vs λ

| λ | Invariance loss |
|---|-----------------|
| 0.005 | 0.461 |
| 0.010 | 0.621 |
| 0.020 | 0.783 |
| 0.040 | 0.938 |
| 0.080 | 1.080 |
| 0.160 | 1.198 |

Increasing λ spreads the representation across more directions, but the invariance loss worsens from 0.461 to 1.198. This is exactly why the smallest loss cannot select λ: λ = 0.005 looks best by invariance loss because it is using too few feature directions.

---

## 4. Why the selector correctly returned “none”

### All 2,000 steps were learning-rate warmup

The configuration requests **10 warmup epochs**. One ImageNet epoch is about **10,000 steps** at batch size 128, but this pilot stops at **2,000 steps**. The script clips warmup to the run length, so learning rate rises for the entire experiment and reaches **4×10⁻⁴ only at the final step**.

Therefore the rank curves have not been observed under a steady learning rate. λ = 0.02 is inside the numerical band at step 2,000, but its rank moved from 25.99 to 29.24 in the last 500 steps. It may soon leave the band. The sweep is a useful **coarse bracket**, not a converged λ search.

The automated selector (`experiments/select_lejepa_lambda.py`) reported: **no eligible lambda**.

---

## 5. Recommended next experiment

### Corrected paper-loss search

- Apply SIGReg separately to each view and use the paper's convex loss.
- Test **λ = {0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.40}**.
- Use **M = 512**, a 500-step warmup, and run every candidate for **5,000 steps**.
- Keep the cosine horizon at the full 100-epoch run so each final checkpoint is resumable.

### Historical acceptance rule (superseded)

1. Final r_eff lies between **21.3 and 32**.
2. Relative rank movement is at most **5%**.
3. Trace stays healthy and losses remain finite.
4. Prefer lower invariance loss among eligible runs.
5. Only then transfer λ with the μP scaling rule.

---

## What we learned

- The historical pooled objective responds monotonically to its λ.
- Its numerical bracket does not support a corrected-loss λ selection,
  width-transfer claim, or downstream-performance conclusion.

---

## Experiment configuration (reference)

| Setting | Value |
|---------|-------|
| Backbone | ViT-Tiny (μP initialization) |
| Dataset | ImageNet-1K (`/projects/p32626/muP-jepa/imagenet-1k`) |
| Batch size | 128 |
| Learning rate | 4×10⁻⁴ (target, after warmup) |
| Warmup | 10 epochs (clipped to run length in pilot) |
| Steps | 2,000 |
| λ grid | 0.005, 0.010, 0.020, 0.040, 0.080, 0.160 |
| Loss convention | `invariance + λ × pooled-view SIGReg` (historical Stable wrapper) |

**Related files:**

- Training script: `experiments/lejepa_pretrain.py`
- Lambda selector: `experiments/select_lejepa_lambda.py`
- Launch script: `experiments/slurm/launch_reference.sh`
- Protocol: `experiments/LEJEPA_VIT_PROTOCOL.md`
