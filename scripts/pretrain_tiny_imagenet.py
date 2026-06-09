from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from vit_from_scratch.config import TrainConfig, ViTConfig
from vit_from_scratch.data import get_tiny_imagenet_loaders
from vit_from_scratch.run_logging import RunLogger, plot_metric_history, timestamped_run_id
from vit_from_scratch.training import (
    build_warmup_cosine_scheduler,
    evaluate,
    lr_schedule_values,
    make_cross_entropy,
    parameter_groups_for_weight_decay,
    train_one_epoch,
)
from vit_from_scratch.utils import count_parameters, get_device, save_checkpoint, set_seed
from vit_from_scratch.vit import ViTForPretraining
from vit_from_scratch.viz import (
    show_cls_attention,
    show_image_grid,
    show_patch_grid,
    show_patch_projection_filters,
    show_positional_similarity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-train mini-ViT on Tiny-ImageNet with runbook artifacts.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--peak-lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-train-steps", type=int, default=None)
    return parser.parse_args()


def save_lr_plot(logger: RunLogger, total_steps: int, peak_lr: float, min_lr: float, warmup_ratio: float) -> None:
    values = lr_schedule_values(total_steps, peak_lr=peak_lr, min_lr=min_lr, warmup_ratio=warmup_ratio)
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.plot(values)
    axis.set_title("linear warmup -> cosine decay")
    axis.set_xlabel("step")
    axis.set_ylabel("lr")
    logger.save_figure(figure, "plots/lr_schedule.png")


def save_epoch_diagnostics(logger: RunLogger, model: ViTForPretraining, images: torch.Tensor, config: ViTConfig, epoch: int, device: torch.device) -> None:
    model.eval()
    with torch.no_grad():
        trace = model.encoder(images[:1].to(device), return_attentions=True)
    figure, _ = show_positional_similarity(model.encoder.pos_embed)
    logger.save_figure(figure, f"plots/positional_similarity_epoch_{epoch:03d}.png")
    figure, _ = show_cls_attention(trace["attentions"][-1], images[0], patch_size=config.patch_size)
    logger.save_figure(figure, f"plots/cls_attention_epoch_{epoch:03d}.png")
    figure, _ = show_patch_projection_filters(model.encoder.patch_embed.proj.weight, count=16)
    logger.save_figure(figure, f"plots/patch_filters_epoch_{epoch:03d}.png")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    model_config = ViTConfig()
    train_config = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    run_id = args.run_id or timestamped_run_id("phase4", "tinyimagenet", "minivit", args.seed)
    logger = RunLogger(Path(args.run_root) / run_id, run_id=run_id)
    logger.capture_command()
    logger.capture_environment()
    logger.capture_git()
    logger.write_notes_template()

    train_loader, val_loader, class_to_idx = get_tiny_imagenet_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        image_size=model_config.image_size,
        num_workers=args.num_workers,
        download=args.download,
    )
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    model = ViTForPretraining(model_config, num_classes=len(class_to_idx)).to(device)
    optimizer = torch.optim.AdamW(
        parameter_groups_for_weight_decay(model, train_config.weight_decay),
        lr=train_config.peak_lr,
    )
    criterion = make_cross_entropy(label_smoothing=train_config.label_smoothing)
    steps_per_epoch = args.max_train_steps or len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        peak_lr=train_config.peak_lr,
        min_lr=train_config.min_lr,
        warmup_ratio=train_config.warmup_ratio,
    )
    logger.write_json(
        "config.json",
        {
            "model_config": model_config,
            "train_config": train_config,
            "num_classes": len(class_to_idx),
            "parameters": count_parameters(model),
            "device": str(device),
            "max_train_steps": args.max_train_steps,
        },
    )
    save_lr_plot(logger, total_steps, train_config.peak_lr, train_config.min_lr, train_config.warmup_ratio)

    fixed_images, fixed_labels = next(iter(train_loader))
    figure, _ = show_image_grid(fixed_images[:16], fixed_labels[:16], class_names=class_names, columns=4)
    logger.save_figure(figure, "samples/train_grid.png")
    figure, _ = show_patch_grid(fixed_images[0], patch_size=model_config.patch_size, image_size=model_config.image_size)
    logger.save_figure(figure, "samples/patch_grid.png")

    metadata = {
        "phase": "phase4",
        "dataset": "tinyimagenet",
        "model": "minivit_pretrain",
        "seed": args.seed,
    }
    rows: list[dict] = []
    global_step = 0
    for epoch in range(args.epochs):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scheduler=scheduler,
            max_steps=args.max_train_steps,
            epoch=epoch,
            start_step=global_step,
            metric_metadata=metadata,
            metric_callback=logger.append_metric,
        )
        global_step += steps_per_epoch
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            epoch=epoch,
            step=global_step,
            metric_metadata=metadata,
            metric_callback=logger.append_metric,
        )
        checkpoint_path = logger.checkpoint_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(
            checkpoint_path,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            config=model_config,
            train=train_metrics,
            val=val_metrics,
            epoch=epoch,
            global_step=global_step,
            run_id=run_id,
        )
        rows.extend(
            [
                {**metadata, "epoch": epoch, "step": global_step, "split": "train", **train_metrics},
                {**metadata, "epoch": epoch, "step": global_step, "split": "val", **val_metrics},
            ]
        )
        logger.save_figure(plot_metric_history(rows, "loss", "Tiny-ImageNet loss"), "plots/train_val_loss.png")
        logger.save_figure(plot_metric_history(rows, "top1", "Tiny-ImageNet top-1"), "plots/train_val_top1.png")
        save_epoch_diagnostics(logger, model, fixed_images, model_config, epoch, device)
        print(f"epoch {epoch}: train={train_metrics} val={val_metrics} checkpoint={checkpoint_path}")


if __name__ == "__main__":
    main()