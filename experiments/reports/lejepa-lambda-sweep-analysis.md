# LeJEPA λ sweep: first ImageNet result

**Status:** Bracket found; no final λ yet  
**Date:** August 22, 2026  
**W&B project:** [LeJEPA-GOAT](https://wandb.ai/magicslabnorthwestern/LeJEPA-GOAT)

Six μP ViT-Tiny runs completed successfully on ImageNet-1K. The sweep identifies the transition from low-rank features to over-isotropic features, but the training schedule prevents a defensible final selection.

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

**Do not transfer λ = 0.02 to larger ViTs yet.** It ends inside the target rank band, but its effective rank is still rising by 11.1%. The next experiment should refine λ between 0.01 and 0.02 and use a short warmup followed by real training at the target learning rate.

---

## 1. What this experiment is doing

### LeJEPA objective

LeJEPA learns image features without labels. Its **invariance loss** makes different augmented views of the same image agree.

**SIGReg** prevents the easy solution where every image receives the same feature. The released code combines them as:

```
L = (1 − λ) × invariance + λ × SIGReg
```

- Small λ emphasizes agreement and risks collapse.
- Large λ spreads features strongly, but can weaken semantic agreement.

### Why effective rank matters

The projector has **d = 64** coordinates. **Effective rank (r_eff)** estimates how many independent directions the embeddings actually use.

The working criterion is **d/3 ≤ r_eff ≤ d/2**, or **21.3 ≤ r_eff ≤ 32** for this setup.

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

λ controls rank monotonically in the useful part of this sweep. λ = 0.005 and 0.01 remain below the band. λ = 0.02 reaches the band. Values at or above 0.04 overshoot it. This **brackets** the useful λ region between 0.01 and 0.02; it does not yet pinpoint the optimum.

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

### Focused search

- Test **λ = 0.0125, 0.015, and 0.0175**.
- Use **M = 1,024** again. The smooth rank response suggests increasing M is not the next remedy.
- Use a warmup that is short relative to the pilot, such as **500 steps**, then train long enough to measure rank under the target learning rate.
- A **5,000-step** minimum is reasonable; **10,000 steps** gives one full ImageNet epoch.

### Acceptance rule

1. Final r_eff lies between **21.3 and 32**.
2. Relative rank movement is at most **5%**.
3. Trace stays healthy and losses remain finite.
4. Prefer lower invariance loss among eligible runs.
5. Only then transfer λ with the μP scaling rule.

---

## What we learned

- **M = 1,024** is sufficient to expose the λ-dependent transition.
- The likely useful region is narrower than the original grid and lies between **0.01 and 0.02**.
- The present evidence supports a **focused rerun**; it does not yet support a width-transfer claim or a downstream-performance conclusion.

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
| Loss convention | `(1 − λ) × invariance + λ × SIGReg` (released LeJEPA) |

**Related files:**

- Training script: `experiments/lejepa_pretrain.py`
- Lambda selector: `experiments/select_lejepa_lambda.py`
- Launch script: `experiments/slurm/launch_reference.sh`
- Protocol: `experiments/LEJEPA_VIT_PROTOCOL.md`
