# LeJEPA Table 2 reproduction handoff

## Target

Reproduce the first LeJEPA row of Table 2 in the LeJEPA paper:

- backbone: ViT-Large (304M parameters);
- pretraining: ImageNet-1K for 100 epochs;
- evaluation: frozen-backbone, 1-shot classification on DTD, Aircraft,
  Cars, CIFAR-10, CIFAR-100, Flowers-102, Food-101, and Oxford Pets;
- reported accuracies: `33.21, 9.37, 3.40, 51.65, 27.01, 48.53,
  17.14, 46.11`, with mean `29.55`.

This is a two-stage experiment. ImageNet-1K self-supervised pretraining creates
the checkpoint. A separate frozen-backbone few-shot evaluator produces Table 2.
The online ImageNet probe in `lejepa_pretrain.py` is a training diagnostic and
is **not** the Table 2 evaluation.

## What the current code establishes

`experiments/lejepa_pretrain.py` uses Stable Pretraining for orchestration and
the pinned official `lejepa` statistical test. Its local `PaperLeJEPA` class
corrects two discrepancies in the pinned Stable Pretraining wrapper:

1. it computes SIGReg separately for each view and then averages;
2. it uses the paper's convex objective
   `(1 - lambda) * invariance + lambda * SIGReg`.

`tests/test_lejepa_loss.py` checks the loss value and projection gradient against
a direct implementation of the paper/MINIMAL equation. This makes the local
loss a suitable starting point for a paper-recipe experiment. Installing and
using the pinned Stable Pretraining `LeJEPA` class directly does not preserve
those two properties.

The current command-line defaults are calibration defaults for the muP project,
not Table 2 defaults. In particular, they select ViT-Tiny, muP, projector
dimension 64, 512 SIGReg slices, batch size 128, and 224/96 crops. Do not launch
Table 2 by accepting the defaults.

## Publicly documented paper recipe

The paper and official repository jointly support the following starting point:

- ordinary timm/standard parametrization, not this project's muP adapter;
- `vit_large_patch14_224` for the first Table 2 row;
- ImageNet-1K, 100 epochs;
- `lambda = 0.05`;
- two global and six local views;
- 17 Epps--Pulley quadrature points over `[-5, 5]`;
- 1024 random slices as the recommended starting point;
- AdamW, nominal learning rate `5e-4`, ViT weight decay `5e-2`;
- bf16 mixed precision;
- linear warmup followed by cosine decay to `initial_lr / 1000`;
- no predictor or register tokens;
- a three-layer BatchNorm/ReLU MLP projector.

The public sources are internally inconsistent on some image details. The
README describes 224-pixel global crops and 98-pixel local crops. The released
ImageNet-1K launch fragments use 238/98 crops, a ViT-L/14 backbone, and a 0.3
patch-mask ratio. Those fragments also set `teacher_student=true`, while the
paper calls encoder SWA optional and recommends the simpler model without a
teacher. These choices must be recorded as experimental variants, not silently
guessed.

## Information the authors have not released

An exact reproduction cannot presently be claimed from public artifacts. The
paper repository does not contain the referenced full `scripts/je.py` training
program or its base configuration. The paper also omits enough Table 2 details
that an open upstream issue asks for the same missing information:

- exact global/per-device batch size;
- exact learning rate and weight decay used for the ViT-L checkpoint;
- whether the reported checkpoint used encoder SWA;
- warmup duration and any checkpoint-selection rule;
- exact 1-shot splits/seeds and the probe learning rate, epochs, augmentations,
  and model-selection protocol.

Upstream issue: <https://github.com/galilai-group/lejepa/issues/41>

Therefore call the first run the **best-public-recipe reproduction attempt**.
Preserve every choice in the saved config so a later author clarification can
be tested without ambiguity.

## DeltaAI execution plan

1. Clone and check out the immutable handoff tag, then create a DeltaAI branch:

   ```bash
   git clone https://github.com/Hibb-bb/muP-jepa.git
   cd muP-jepa
   git checkout lejepa-table2-handoff-v1
   git switch -c table2-deltaai
   ```

2. Keep the paper loss and pinned SIGReg tests unchanged. Add a distinct
   `table2_public_recipe` entry point/config rather than changing the muP
   calibration defaults.

3. Make crop resolutions, devices/nodes, and DDP strategy explicit. Start with
   standard parametrization, ViT-L/14, `lambda=0.05`, `M=1024`, projector
   dimension 512, two global plus six local views, and a global batch of 512.
   Treat 224/98 versus 238/98 and no-SWA versus SWA as named variants if compute
   permits. Do not accidentally interpret batch 512 as *per GPU*.

4. Before the 100-epoch allocation, run a short multi-GPU smoke test and verify:

   - the effective global batch and number/shape of views;
   - finite invariance, SIGReg, and combined losses;
   - identical SIGReg directions across DDP ranks;
   - optimizer LR and warmup/cosine horizon;
   - full-state checkpoint save and resume;
   - that the backbone receives no gradient from the detached online probe.

5. Save the final backbone checkpoint and first validate the reported
   ImageNet-1K online/frozen-linear behavior. A failure there should be debugged
   before running all eight transfer datasets.

6. Implement Table 2 evaluation as a separate program. Freeze the backbone,
   concatenate ViT CLS features from the last two blocks, normalize them, and
   train only a linear classifier. The public README specifies AdamW,
   weight decay `1e-6`, and linear-warmup/cosine scheduling, but not the exact
   LR or duration. Run several predetermined 1-shot draws per class, report
   mean and standard deviation, and preserve the sampled indices.

7. Compare all eight dataset values and their mean with Table 2. Report the
   result as exact reproduction only if the missing upstream choices are later
   resolved; otherwise report both the score and every known protocol delta.

## Primary sources

- Paper: <https://arxiv.org/abs/2511.08544>
- Official repository: <https://github.com/galilai-group/lejepa>
- Minimal implementation: <https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md>
- Missing Table 2 details: <https://github.com/galilai-group/lejepa/issues/41>
- Stable wrapper discrepancy: <https://github.com/galilai-group/stable-pretraining/issues/413>
