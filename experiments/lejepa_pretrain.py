#!/usr/bin/env python
"""SLURM entry point built on the pinned official LeJEPA implementations.

The LeJEPA model/training framework comes from:

* stable-pretraining @ 9aa93f8b6153eebb73f57d4853ccf8a13d848310
* lejepa            @ c293d291ca87cd4fddee9d3fffe4e914c7272052

This file only adds the experiment-specific muP adapter, trace/effective-rank
diagnostics, CLI configuration, and local ImageFolder support.
"""

from __future__ import annotations

import argparse
import json
import math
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
from stable_pretraining.methods.lejepa import LeJEPA, LeJEPAOutput


STABLE_PRETRAINING_COMMIT = "9aa93f8b6153eebb73f57d4853ccf8a13d848310"
LEJEPA_COMMIT = "c293d291ca87cd4fddee9d3fffe4e914c7272052"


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

    data = spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            num_workers=args.workers,
            drop_last=True,
            persistent_workers=args.workers > 0,
            shuffle=True,
        ),
        val=torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.eval_batch_size,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            shuffle=False,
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


def apply_mup(model: LeJEPA, reference_width: int) -> dict[int, float]:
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
    model: LeJEPA,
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
def trace_calibrate(model: LeJEPA, global_views: list[torch.Tensor]) -> tuple[float, float]:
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

        if getattr(self.model, "_needs_trace_calibration", False):
            trace_before, scale = trace_calibrate(self.model, global_views)
            self.model._needs_trace_calibration = False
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
    """Log covariance trace and the manuscript's participation-ratio rank."""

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
        trace = torch.trace(covariance)
        frobenius_sq = covariance.square().sum()
        r_eff = trace.square() / frobenius_sq.clamp_min(1e-30)
        pl_module.log("repr/trace", trace, rank_zero_only=True)
        pl_module.log("repr/r_eff", r_eff, rank_zero_only=True)
        pl_module.log(
            "repr/r_eff_fraction",
            r_eff / self.projection_dim,
            rank_zero_only=True,
        )


def make_projector(model: LeJEPA, projection_dim: int) -> nn.Module:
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


def main(args: argparse.Namespace) -> None:
    pl.seed_everything(args.seed, workers=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    spt.set(cache_dir=str(output / "spt-cache"))
    config = {
        **vars(args),
        "stable_pretraining_commit": STABLE_PRETRAINING_COMMIT,
        "lejepa_commit": LEJEPA_COMMIT,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))

    data, n_classes = make_data(args)
    model = LeJEPA(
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
    model._needs_trace_calibration = args.parametrization == "mup"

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

    full_steps = len(data.train) * args.epochs
    total_steps = min(full_steps, args.max_steps) if args.max_steps > 0 else full_steps
    warmup_steps = min(len(data.train) * args.warmup_epochs, total_steps)
    module = spt.Module(
        model=model,
        forward=lejepa_forward,
        optim={
            "optimizer": optimizer,
            "scheduler": scheduler_factory(total_steps, warmup_steps, 1e-3),
            "interval": "step",
        },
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
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=output / "checkpoints",
            filename="lejepa-{epoch:03d}-{step}",
            save_last=True,
            every_n_epochs=args.checkpoint_every,
            save_top_k=-1,
        ),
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
        val_check_interval=(
            args.val_check_interval if args.val_check_interval > 0 else 1.0
        ),
    )
    spt.Manager(trainer=trainer, module=module, data=data)()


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
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--model", default="vit_tiny_patch16_224")
    parser.add_argument("--parametrization", choices=["standard", "mup"], default="mup")
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--mup-lr-reference", type=int, default=192)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)

    parser.add_argument("--lamb", type=float, default=0.05)
    parser.add_argument("--m-slices", type=int, default=1024)
    parser.add_argument("--n-points", type=int, default=17)
    parser.add_argument("--t-max", type=float, default=5.0)
    parser.add_argument("--global-views", type=int, default=2)
    parser.add_argument("--local-views", type=int, default=6)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--warmup-epochs", type=int, default=10)

    parser.add_argument("--stats-samples", type=int, default=4096)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--val-check-interval", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=10)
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
