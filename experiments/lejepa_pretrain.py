#!/usr/bin/env python
"""SLURM entry point built on the pinned official LeJEPA implementations.

The LeJEPA model/training framework comes from:

* stable-pretraining @ 9aa93f8b6153eebb73f57d4853ccf8a13d848310
* lejepa            @ c293d291ca87cd4fddee9d3fffe4e914c7272052

Stable Pretraining supplies the training framework and model backbone.  The
local ``PaperLeJEPA`` subclass restores the per-view convex loss printed in the
LeJEPA paper and MINIMAL.md.  This file also adds the experiment-specific muP
adapter, trace/effective-rank diagnostics, CLI configuration, and local
ImageFolder support.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import lightning as pl
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchmetrics
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from torchvision.datasets import ImageFolder

import stable_pretraining as spt
from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley
from stable_pretraining.backbone import MLP
from stable_pretraining.data import transforms
from stable_pretraining.methods.lejepa import LeJEPA as StableLeJEPA
from stable_pretraining.methods.lejepa import LeJEPAOutput


STABLE_PRETRAINING_COMMIT = "9aa93f8b6153eebb73f57d4853ccf8a13d848310"
LEJEPA_COMMIT = "c293d291ca87cd4fddee9d3fffe4e914c7272052"


class PaperLeJEPA(StableLeJEPA):
    """LeJEPA with the paper/MINIMAL per-view convex objective."""

    @staticmethod
    def _compute_loss(
        all_projected: torch.Tensor,
        n_global: int,
        sigreg: SlicingUnivariateTest,
        lamb: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0.0 <= lamb <= 1.0:
            raise ValueError(f"paper lambda must lie in [0, 1], got {lamb}")

        centers = all_projected[:n_global].mean(0)
        inv_loss = (centers.unsqueeze(0) - all_projected).square().mean()

        # SlicingUnivariateTest accepts (*, B, D).  Keeping the view dimension
        # makes EppsPulley form one empirical characteristic function per view;
        # its mean reduction then averages over both views and random slices.
        sigreg_loss = sigreg(all_projected)
        loss = (1.0 - lamb) * inv_loss + lamb * sigreg_loss
        return loss, inv_loss, sigreg_loss


# ---------------------------------------------------------------------------
# Official LeJEPA transforms and datasets


def photometric_transforms() -> list:
    """Exact transform family from the official LeJEPA Imagenette benchmark."""
    return [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.2,
            hue=0.1,
            p=0.8,
        ),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=0.5),
        transforms.RandomSolarize(threshold=128, p=0.2),
    ]


def global_transform():
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((224, 224), scale=(0.3, 1.0)),
        *photometric_transforms(),
        transforms.ToImage(**spt.data.static.ImageNet),
    )


def local_transform():
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((96, 96), scale=(0.05, 0.3)),
        *photometric_transforms(),
        transforms.ToImage(**spt.data.static.ImageNet),
    )


def validation_transform():
    return transforms.Compose(
        transforms.RGB(),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToImage(**spt.data.static.ImageNet),
    )


def make_data(args: argparse.Namespace) -> tuple[spt.data.DataModule, int]:
    train_transform = transforms.MultiViewTransform(
        {
            **{
                f"global_{index}": global_transform()
                for index in range(args.global_views)
            },
            **{
                f"local_{index}": local_transform()
                for index in range(args.local_views)
            },
        }
    )

    if args.dataset == "imagenette":
        train_dataset = spt.data.HFDataset(
            "frgfm/imagenette",
            data_dir="320px",
            split="train",
            revision="refs/convert/parquet",
            cache_dir=args.data_root,
            transform=train_transform,
        )
        val_dataset = spt.data.HFDataset(
            "frgfm/imagenette",
            data_dir="320px",
            split="validation",
            revision="refs/convert/parquet",
            cache_dir=args.data_root,
            transform=validation_transform(),
        )
        n_classes = 10
    elif args.dataset == "hf-imagenet":
        train_dataset = spt.data.HFDataset(
            "ILSVRC/imagenet-1k",
            split="train",
            cache_dir=args.data_root,
            transform=train_transform,
        )
        val_dataset = spt.data.HFDataset(
            "ILSVRC/imagenet-1k",
            split="validation",
            cache_dir=args.data_root,
            transform=validation_transform(),
        )
        n_classes = 1000
    else:
        root = Path(args.data_root)
        train_root, val_root = root / "train", root / "val"
        if not train_root.is_dir() or not val_root.is_dir():
            raise FileNotFoundError(
                f"Expected ImageNet folders at {train_root} and {val_root}"
            )
        raw_train = ImageFolder(train_root)
        raw_val = ImageFolder(val_root)
        if raw_train.classes != raw_val.classes:
            raise ValueError("train/ and val/ class mappings differ")
        train_dataset = spt.data.FromTorchDataset(
            raw_train,
            names=["image", "label"],
            transform=train_transform,
        )
        val_dataset = spt.data.FromTorchDataset(
            raw_val,
            names=["image", "label"],
            transform=validation_transform(),
        )
        n_classes = len(raw_train.classes)

    loader_kwargs: dict[str, Any] = {
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
        "pin_memory": args.pin_memory,
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    data = spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            drop_last=True,
            shuffle=True,
            **loader_kwargs,
        ),
        val=torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            **loader_kwargs,
        ),
    )
    return data, n_classes


# ---------------------------------------------------------------------------
# Thin muP adapter around the official model


def fan_in_out(module: nn.Module) -> tuple[int, int]:
    if isinstance(module, nn.Linear):
        return module.in_features, module.out_features
    if isinstance(module, nn.Conv2d):
        return module.in_channels * math.prod(module.kernel_size), module.out_channels
    raise TypeError(type(module).__name__)


def apply_mup(model: StableLeJEPA, reference_width: int) -> dict[int, float]:
    """Apply the draft's muP init/attention rules to official model modules."""
    lr_multipliers: dict[int, float] = {}
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, (nn.Linear, nn.Conv2d)):
                continue
            n_in, n_out = fan_in_out(module)
            std = math.sqrt(n_out / n_in) / (math.sqrt(n_in) + math.sqrt(n_out))
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            lr_multipliers[id(module.weight)] = reference_width / n_in

        # timm ViTs use a combined QKV matrix.
        for block in getattr(model.backbone, "blocks", []):
            attention = getattr(block, "attn", None)
            if attention is None or not hasattr(attention, "qkv"):
                continue
            width = attention.qkv.out_features // 3
            attention.qkv.weight[:width].zero_()
            if attention.qkv.bias is not None:
                attention.qkv.bias[:width].zero_()
            # timm's fused SDPA path otherwise supplies its own
            # 1/sqrt(d_head) scale and bypasses attention.scale.
            if hasattr(attention, "fused_attn"):
                attention.fused_attn = False
            attention.scale = 1.0 / attention.head_dim
    return lr_multipliers


def optimizer_factory(
    model: StableLeJEPA,
    lr_multipliers: dict[int, float],
    base_lr: float,
    weight_decay: float,
):
    """Return the optimizer callable expected by stable-pretraining."""

    def create(_parameters):
        groups: dict[float, list[nn.Parameter]] = defaultdict(list)
        for parameter in model.parameters(with_callbacks=False):
            if parameter.requires_grad:
                groups[lr_multipliers.get(id(parameter), 1.0)].append(parameter)
        return torch.optim.AdamW(
            [
                {
                    "params": parameters,
                    "lr": base_lr * multiplier,
                    "initial_lr": base_lr * multiplier,
                    "weight_decay": weight_decay,
                }
                for multiplier, parameters in sorted(groups.items())
            ],
            betas=(0.9, 0.999),
        )

    return create


def scheduler_factory(total_steps: int, warmup_steps: int, final_ratio: float):
    """Cosine schedule that preserves every muP parameter-group LR ratio."""

    def create(optimizer):
        def multiplier(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return 0.01 + 0.99 * (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return final_ratio + (1.0 - final_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)

    return create


def last_linear(module: nn.Module) -> nn.Linear:
    linears = [child for child in module.modules() if isinstance(child, nn.Linear)]
    if not linears:
        raise RuntimeError("Projector contains no Linear layer")
    return linears[-1]


@torch.no_grad()
def trace_calibrate(
    model: StableLeJEPA, global_views: list[torch.Tensor]
) -> tuple[float, float]:
    features = model.backbone(torch.cat(global_views))
    projection = model.projector(features).float()
    local_sum = projection.sum(0)
    local_square_sum = projection.square().sum(0)
    local_count = torch.tensor(
        float(projection.shape[0]), device=projection.device, dtype=torch.float32
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_sum)
        dist.all_reduce(local_square_sum)
        dist.all_reduce(local_count)
    mean = local_sum / local_count
    trace_before = (local_square_sum / local_count - mean.square()).sum().item()
    target_dim = projection.shape[-1]
    scale = math.sqrt(target_dim / max(trace_before, 1e-30))
    last_linear(model.projector).weight.mul_(scale)
    return trace_before, scale


# ---------------------------------------------------------------------------
# Official forward plus diagnostics


def lejepa_forward(self: spt.Module, batch: dict, stage: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    images = batch.get("image")
    if stage == "fit":
        global_views = [
            batch[key]["image"] for key in batch if key.startswith("global")
        ]
        local_views = [
            batch[key]["image"] for key in batch if key.startswith("local")
        ]
        labels = next(
            batch[key]["label"]
            for key in batch
            if key.startswith("global") or key.startswith("local")
        )

        if not bool(self.model.trace_calibrated.item()):
            trace_before, scale = trace_calibrate(self.model, global_views)
            self.model.trace_calibrated.fill_(True)
            self.log("init/trace_before", trace_before, on_step=True)
            self.log("init/head_scale", scale, on_step=True)

        output: LeJEPAOutput = self.model.forward(
            global_views=global_views,
            local_views=local_views,
        )
        out["label"] = labels.repeat(len(global_views)).long()
        self.log(
            "train/sigreg",
            output.sigreg_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/inv",
            output.inv_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/lejepa",
            output.loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    else:
        output = self.model.forward(images=images)
        out["label"] = batch["label"].long()
        out["projection"] = self.model.projector(output.embedding)

    out["loss"] = output.loss
    out["embedding"] = output.embedding
    return out


class EffectiveRank(Callback):
    """Log the held-out covariance spectrum used by the health criterion."""

    def __init__(self, max_samples: int, projection_dim: int):
        super().__init__()
        self.max_samples = max_samples
        self.projection_dim = projection_dim
        self._parts: list[torch.Tensor] = []
        self._count = 0

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._parts = []
        self._count = 0

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ) -> None:
        if self._count >= self.max_samples or "projection" not in outputs:
            return
        take = min(outputs["projection"].shape[0], self.max_samples - self._count)
        self._parts.append(outputs["projection"][:take].detach().float().cpu())
        self._count += take

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        local = (
            torch.cat(self._parts)
            if self._parts
            else torch.empty(0, self.projection_dim)
        )
        if dist.is_available() and dist.is_initialized():
            gathered: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local.numpy())
            arrays = [torch.from_numpy(value) for value in gathered if len(value)]
            values = torch.cat(arrays)[: self.max_samples] if arrays else local
        else:
            values = local
        if trainer.global_rank != 0 or values.shape[0] < 2:
            return
        centered = values - values.mean(0, keepdim=True)
        covariance = centered.T @ centered / centered.shape[0]
        eigenvalues = torch.linalg.eigvalsh(covariance)
        trace = torch.trace(covariance)
        frobenius_sq = covariance.square().sum()
        r_eff = trace.square() / frobenius_sq.clamp_min(1e-30)
        mean_norm = values.mean(0).norm()
        pl_module.log("repr/trace", trace, rank_zero_only=True)
        pl_module.log("repr/r_eff", r_eff, rank_zero_only=True)
        pl_module.log("repr/eig_min", eigenvalues[0], rank_zero_only=True)
        pl_module.log("repr/eig_max", eigenvalues[-1], rank_zero_only=True)
        pl_module.log(
            "repr/eig_max_to_mean",
            eigenvalues[-1] / (trace / self.projection_dim).clamp_min(1e-30),
            rank_zero_only=True,
        )
        pl_module.log(
            "repr/eig_min_to_mean",
            eigenvalues[0] / (trace / self.projection_dim).clamp_min(1e-30),
            rank_zero_only=True,
        )
        pl_module.log("repr/mean_norm", mean_norm, rank_zero_only=True)
        pl_module.log(
            "repr/r_eff_fraction",
            r_eff / self.projection_dim,
            rank_zero_only=True,
        )


class TrainingThroughput(Callback):
    """Log end-to-end train throughput, including data loading and transforms."""

    def __init__(self, batch_size: int, views: int, log_every: int):
        super().__init__()
        self.batch_size = batch_size
        self.views = views
        self.log_every = max(log_every, 1)
        self._last_batch_end: float | None = None
        self._elapsed = 0.0
        self._intervals = 0

    def _reset_window(self) -> None:
        self._last_batch_end = None
        self._elapsed = 0.0
        self._intervals = 0

    def on_train_start(self, trainer, pl_module) -> None:
        self._reset_window()

    def on_validation_start(self, trainer, pl_module) -> None:
        # Do not charge validation time to training throughput.
        self._reset_window()

    def on_validation_end(self, trainer, pl_module) -> None:
        self._reset_window()

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ) -> None:
        now = time.perf_counter()
        if self._last_batch_end is not None:
            self._elapsed += now - self._last_batch_end
            self._intervals += 1
        self._last_batch_end = now
        if self._intervals < self.log_every or self._elapsed <= 0:
            return
        steps_per_second = self._intervals / self._elapsed
        pl_module.log(
            "perf/train_steps_per_second", steps_per_second, on_step=True
        )
        pl_module.log(
            "perf/train_examples_per_second",
            steps_per_second * self.batch_size,
            on_step=True,
        )
        pl_module.log(
            "perf/train_views_per_second",
            steps_per_second * self.batch_size * self.views,
            on_step=True,
        )
        self._elapsed = 0.0
        self._intervals = 0


class FinalCheckpoint(Callback):
    """Always write an exact full-state checkpoint when fitting finishes."""

    def __init__(self, checkpoint_callback: ModelCheckpoint):
        super().__init__()
        self.checkpoint_callback = checkpoint_callback

    def on_train_end(self, trainer, pl_module) -> None:
        checkpoint_dir = Path(self.checkpoint_callback.dirpath)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(checkpoint_dir / "final.ckpt", weights_only=False)


def make_projector(model: StableLeJEPA, projection_dim: int) -> nn.Module:
    """Official default projector with a configurable final dimension."""
    return nn.Sequential(
        nn.Linear(model.embed_dim, 512, bias=True),
        MLP(
            in_channels=512,
            hidden_channels=[2048, 2048, projection_dim],
            norm_layer="batch_norm",
            activation_layer=nn.ReLU,
            inplace=True,
            dropout=0.0,
        ),
    )


def make_loggers(args: argparse.Namespace):
    loggers: list[Any] = [
        CSVLogger(save_dir=args.output_dir, name="csv"),
    ]
    if args.wandb_mode != "disabled":
        loggers.append(
            WandbLogger(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                name=args.run_name or Path(args.output_dir).name,
                save_dir=args.output_dir,
                offline=args.wandb_mode == "offline",
                log_model=False,
            )
        )
    return loggers


def resolve_training_steps(
    args: argparse.Namespace, steps_per_epoch: int
) -> tuple[int, int, int]:
    """Return (full horizon, scheduler horizon, warmup) in optimizer steps."""
    full_steps = steps_per_epoch * args.epochs
    schedule_steps = args.schedule_steps if args.schedule_steps > 0 else full_steps
    stop_steps = args.max_steps if args.max_steps > 0 else full_steps
    if schedule_steps < stop_steps:
        raise ValueError(
            f"schedule_steps ({schedule_steps}) must be >= the training stop "
            f"step ({stop_steps}); otherwise cosine is exhausted before training ends"
        )
    if args.warmup_steps is None:
        warmup_steps = steps_per_epoch * args.warmup_epochs
    else:
        warmup_steps = args.warmup_steps
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if warmup_steps >= schedule_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be smaller than schedule_steps "
            f"({schedule_steps})"
        )
    return full_steps, schedule_steps, warmup_steps


def main(args: argparse.Namespace) -> None:
    pl.seed_everything(args.seed, workers=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Our explicit checkpoint callback writes last.ckpt at a step interval, so
    # the Manager's second epoch-only requeue callback would only duplicate it.
    spt.set(
        cache_dir=str(output / "spt-cache"),
        requeue_checkpoint=False,
    )

    data, n_classes = make_data(args)
    full_steps, schedule_steps, warmup_steps = resolve_training_steps(
        args, len(data.train)
    )
    config = {
        **vars(args),
        "loss_convention": "paper_per_view_convex",
        "resolved_full_steps": full_steps,
        "resolved_schedule_steps": schedule_steps,
        "resolved_stop_steps": args.max_steps if args.max_steps > 0 else full_steps,
        "resolved_warmup_steps": warmup_steps,
        "slurm_cpus_per_task": int(os.environ.get("SLURM_CPUS_PER_TASK", 0)),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "experiment_git_commit": os.environ.get("LEJEPA_EXPERIMENT_COMMIT", ""),
        "stable_pretraining_commit": STABLE_PRETRAINING_COMMIT,
        "lejepa_commit": LEJEPA_COMMIT,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))

    model = PaperLeJEPA(
        encoder_name=args.model,
        lamb=args.lamb,
        n_slices=args.m_slices,
        t_max=args.t_max,
        n_points=args.n_points,
        drop_path_rate=args.drop_path_rate,
    )
    model.projector = make_projector(model, args.proj_dim)
    # Use the statistical-test implementation from the pinned official lejepa repo.
    model.sigreg = SlicingUnivariateTest(
        EppsPulley(t_max=args.t_max, n_points=args.n_points),
        num_slices=args.m_slices,
    )
    # A buffer survives both explicit resume and SLURM requeue. A plain Python
    # flag would reset to False/True on process restart and recalibrate the head.
    model.register_buffer(
        "trace_calibrated",
        torch.tensor(args.parametrization != "mup", dtype=torch.bool),
    )

    lr_multipliers: dict[int, float] = {}
    if args.parametrization == "mup":
        lr_multipliers = apply_mup(model, args.mup_lr_reference)
        optimizer = optimizer_factory(
            model,
            lr_multipliers,
            args.learning_rate,
            args.weight_decay,
        )
    else:
        optimizer = {
            "type": "AdamW",
            "lr": args.learning_rate,
            "weight_decay": args.weight_decay,
            "betas": (0.9, 0.999),
        }

    module = spt.Module(
        model=model,
        forward=lejepa_forward,
        optim={
            "optimizer": optimizer,
            "scheduler": scheduler_factory(
                schedule_steps, warmup_steps, args.final_lr_ratio
            ),
            "interval": "step",
        },
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=output / "checkpoints",
        filename="lejepa-{epoch:03d}-{step}",
        save_last=True,
        save_top_k=-1,
        every_n_train_steps=args.checkpoint_every_steps,
        every_n_epochs=None,
        save_on_train_epoch_end=False,
        save_on_exception=True,
    )
    callbacks = [
        spt.callbacks.OnlineProbe(
            module,
            name="linear_probe",
            input="embedding",
            target="label",
            probe=nn.Linear(model.embed_dim, n_classes),
            loss=nn.CrossEntropyLoss(),
            metrics={
                "top1": torchmetrics.classification.MulticlassAccuracy(n_classes),
                "top5": torchmetrics.classification.MulticlassAccuracy(
                    n_classes, top_k=min(5, n_classes)
                ),
            },
            optimizer={"type": "AdamW", "lr": 0.03, "weight_decay": 1e-6},
        ),
        EffectiveRank(args.stats_samples, args.proj_dim),
        TrainingThroughput(
            args.batch_size,
            args.global_views + args.local_views,
            args.throughput_log_every,
        ),
        LearningRateMonitor(logging_interval="step"),
        checkpoint_callback,
        FinalCheckpoint(checkpoint_callback),
    ]

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=make_loggers(args),
        precision="bf16-mixed",
        accelerator="gpu",
        devices=1,
        default_root_dir=args.output_dir,
        log_every_n_steps=args.log_every,
        check_val_every_n_epoch=args.eval_every,
        limit_val_batches=(
            args.limit_val_batches if args.limit_val_batches > 0 else 1.0
        ),
        val_check_interval=(
            args.val_check_interval if args.val_check_interval > 0 else 1.0
        ),
    )
    resume_from = str(Path(args.resume_from).resolve()) if args.resume_from else None
    spt.Manager(
        trainer=trainer,
        module=module,
        data=data,
        ckpt_path=resume_from,
        weights_only=False,
    )()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        choices=["imagenette", "hf-imagenet", "imagefolder"],
        default="imagenette",
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="")
    parser.add_argument(
        "--resume-from",
        default="",
        help="Absolute full-state checkpoint path; max-steps remains the total stop step",
    )
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--model", default="vit_tiny_patch16_224")
    parser.add_argument("--parametrization", choices=["standard", "mup"], default="mup")
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--mup-lr-reference", type=int, default=192)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)

    parser.add_argument("--lamb", type=float, default=0.05)
    parser.add_argument("--m-slices", type=int, default=512)
    parser.add_argument("--n-points", type=int, default=17)
    parser.add_argument("--t-max", type=float, default=5.0)
    parser.add_argument("--global-views", type=int, default=2)
    parser.add_argument("--local-views", type=int, default=6)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Exact warmup length; overrides warmup-epochs when provided",
    )
    parser.add_argument(
        "--schedule-steps",
        type=int,
        default=0,
        help="Cosine horizon; 0 uses epochs * steps/epoch even when max-steps stops early",
    )
    parser.add_argument("--final-lr-ratio", type=float, default=1e-3)

    parser.add_argument("--stats-samples", type=int, default=4096)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--throughput-log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--val-check-interval", type=int, default=0)
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=0,
        help="0 evaluates the full validation set; calibration uses a fixed subset",
    )
    parser.add_argument("--checkpoint-every-steps", type=int, default=500)
    parser.add_argument("--wandb-project", default="LeJEPA-GOAT")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
