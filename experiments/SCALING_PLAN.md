# Scaling plan: from Table 1 to scaling laws and a large-scale LeJEPA run

Everything below is parameterized by **Table 1 (tab:prescriptions)** of the paper:
no hyperparameter is ever re-tuned at scale; each is *set* by its table row.
Goal (1): plot scaling-law curves. Goal (2): train LeJEPA at large scale by
zero-shot transfer.

## The recipe box (Table 1, operationalized)

| knob | rule at scale | table row |
|---|---|---|
| init std (all linears) | spectral: `sqrt(n_out/n_in)/(sqrt(n_in)+sqrt(n_out))` | init row |
| embedding scale | trace-calibrate at init (`--calibrate-scale`) | readout row |
| per-layer lr | SGD: `base_lr * n_out/n_in`; Adam: `base_lr * 256/n_in` | lr rows |
| base lr | tuned ONCE at the smallest scale, then frozen | (P1 validates) |
| lambda | tuned ONCE at smallest scale **by trace matching** (`tr Σ ≈ d σ²`), frozen at proportional width | width row |
| lambda if B changes | multiply by `sqrt(B'/B)` | batch row |
| M | grow with width: `M = max(16, d/8)` | budget row (`MT ≳ d²`) |
| lambda warmup | linear ramp over first 2–5% of steps | state row (`∝ 1/ǧ`) |
| sigma, rho | fixed constants, never scaled with d | sigma-rho row |

---

## Part 1 — scaling-law curves

### S1. Performance vs. scale under zero-shot transfer (the headline curve)
Width ladder `d ∈ {64, 128, 256, 512, 1024, 2048}`, `n = 4d` (0.8M → 170M params),
all HPs from the recipe box, tuned only at `d = 64`. Plot linear-probe **error**
and `eval_pred` vs. params N (log–log); fit `err(N) = a·N^(-α) + c`.

- **Success criteria:** monotone improvement with width ("wider is always
  better", the TP5 criterion) and a clean power-law segment.
- **Contrast arm:** same ladder under `--parametrization standard` with the
  small-scale-tuned lr — expected to degrade at large width; that contrast IS
  the practical value of the table.
- Runnable today:
  ```bash
  for D in 64 128 256 512 1024 2048; do
    python lambda_ladder.py --dataset cifar100 --calibrate-scale --lr 0.3 \
      --lambdas <LAMBDA_STAR> --dims $D --seeds 3 --steps 5000 \
      --n_ssl 50000 --log-every 100 --M $((D/8<16 ? 16 : D/8)) --out s1.json
  done
  ```
  (`<LAMBDA_STAR>` = trace-matched value from the P2 drift run; bracket it with
  ×2 and ÷2 arms at the largest d as a transfer check.)

### S2. The budget law as a curve collapse (theory-native scaling law)
The theory's own scaling law is `MT ~ d²` for isotropization. Test it as a
collapse plot: record `r_eff(t)/d` trajectories (`--log-every`) and replot
against rescaled time `τ = t·M/d²`.

- Arms: d-sweep `{64,...,1024}` at fixed `M=16`; M-sweep `{4,16,64,256}` at
  fixed `d=256`. Single seed each, `--steps 20000`, λ at trace-matched value.
- **Success:** all trajectories collapse onto one master curve in τ. Partial
  collapse under `t·M/(d·r)` instead would indicate the anti-collapse (small-r)
  regime — also informative, and distinguishable.
- This is the "Chinchilla moment" of the theory: a predicted exponent (2)
  measured as a curve collapse.

### S3. Compute-optimal allocation (Chinchilla-style)
Fixed FLOP budgets `C ∈ {1,2,4,8} × C₀` (C ≈ params × T × B). At each budget,
grid a few allocations of (d, T, B, M) with all HPs from the recipe box; plot
the probe-error frontier vs. C and fit the allocation exponents (d* ∝ C^a,
T* ∝ C^b).

- **SIGReg-specific prediction:** M is nearly free (cost ~ d·M per batch vs.
  ~N·B for the backbone), so the optimal allocation grows M to keep
  `M·T ≳ d²` satisfied — "scale width and sketches together, steps sublinearly."
- Deliverable: the compute-optimal SIGReg recipe, stated like a Chinchilla rule.

---

## Part 2 — training LeJEPA at large scale (R1)

**Stage 0 (gate).** Integrate P1–P4 results first: P1 fixes the transferred
base lr; P2 decides flat-λ vs. trace-matching-per-scale (G2 below); P4 decides
the optimizer at scale.

**Stage 1 — MLP max-out (runnable with current code).** `d = 2048/4096`,
`n = 4d` (170M–670M params), full 50k images, `T = 50k` steps, recipe-box HPs,
one run per size plus a λ×2 / λ÷2 bracket at the largest size only (3 runs)
to certify the transfer held. This is the cheapest credible "we trained a
large LeJEPA without tuning it" demonstration.

**Stage 2 — ViT ladder (needs `vit_ladder.py`, ~a day of code).**
ViT-{width 96, 192, 384, 768}, patch 4, on CIFAR-100 → TinyImageNet;
embedding d = width (proportional by construction). Spectral init + per-layer
lr on every linear map (qkv, proj, MLP); trace calibration at the output;
optimizer per P4's verdict; `M = d/8`; λ tuned once at width-96 by trace
matching. **Success:** wider-always-better across the ladder + flat λ bracket
at the top — LeJEPA's own robustness claim, now with a mechanism and a recipe.

**Stage 3 (flagship, optional).** LeJEPA ViT-S on TinyImageNet / STL-10
unlabeled (~100k images) with fully transferred HPs; compare probe accuracy
against published small-scale SSL baselines. This is the demo figure for the
paper's practical claim.

---

## Decision gates

- **G1 (after P1):** lr transfers under muP → S1 needs no per-scale lr tuning.
  If not: tune lr per scale (plan degrades gracefully; the table's lr row is
  then the finding at stake).
- **G2 (after P2):** λ* flat → freeze λ across S1/R1. λ* slowly drifting →
  replace "frozen λ" with the probe-free **trace-matching auto-rule** (short
  pilot at each scale, pick λ with tr Σ/dσ² ≈ 1); still zero probe evaluations.
- **G3 (after P4):** AdamW works under muP-Adam → use it for R1 stages 2–3
  (realism); else SGD+momentum throughout and Adam becomes the paper's stated
  open problem.
- **G4 (after S2):** budget law confirmed → the `M = max(16, d/8)` growth rule
  is mandatory at scale; refuted → drop the M row to "constant M suffices"
  (also a finding).

## Compute budget (A100-hours, rough)

| item | est. |
|---|---|
| S1 ladder + standard contrast + brackets | 12–24 |
| S2 collapse (both sweeps) | ~6 |
| S3 frontier (4 budgets × ~6 allocations) | ~24 |
| R1 stage 1 (MLP max-out) | ~12 |
| R1 stage 2 (ViT ladder) | 24–48 |
| **total** | **~80–120** |

## Infra checklist

- [x] trace calibration (`--calibrate-scale`)
- [x] per-layer muP lr, SGD + AdamW variants
- [x] end-of-training `eval_loss` (TP5 plots)
- [x] trajectory logging (`--log-every`) for S2
- [ ] `fit_scaling.py`: power-law fits + bootstrap CIs + collapse plots (write when S1/S2 data lands)
- [ ] `vit_ladder.py`: ViT encoder with spectral init/per-layer lr (write after P1–P4)
- [ ] TinyImageNet loader (HF CDN route, same pattern as cifar100)
