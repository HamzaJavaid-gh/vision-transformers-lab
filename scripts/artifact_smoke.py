from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from vit_from_scratch.config import ViTConfig
from vit_from_scratch.patch_embedding import patchify
from vit_from_scratch.run_logging import RunLogger, plot_metric_history, timestamped_run_id
from vit_from_scratch.training import (
    build_warmup_cosine_scheduler,
    evaluate,
    make_cross_entropy,
    parameter_groups_for_weight_decay,
    train_one_epoch,
)
from vit_from_scratch.utils import count_parameters, get_device, save_checkpoint, set_seed
from vit_from_scratch.vit import ViTForImageClassification


IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return (images.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)


def make_synthetic_dataset(size: int, image_size: int, num_classes: int) -> TensorDataset:
    images = torch.rand(size, 3, image_size, image_size)
    labels = torch.arange(size) % num_classes
    images = (images - IMAGENET_MEAN) / IMAGENET_STD
    return TensorDataset(images, labels)


def save_image_grid(logger: RunLogger, images: torch.Tensor, labels: torch.Tensor, relative_path: str) -> None:
    images = denormalize(images)
    count = min(8, images.shape[0])
    columns = 4
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2, rows * 2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for index, axis in enumerate(axes):
        axis.axis("off")
        if index < count:
            axis.imshow(images[index].permute(1, 2, 0))
            axis.set_title(f"label {int(labels[index])}")
    logger.save_figure(figure, relative_path)


def save_patch_grid(logger: RunLogger, image: torch.Tensor, patch_size: int, relative_path: str) -> None:
    image = denormalize(image.unsqueeze(0))[0]
    patches = patchify(image.unsqueeze(0), patch_size)[0].view(-1, 3, patch_size, patch_size)
    columns = int(patches.shape[0] ** 0.5)
    figure, axes = plt.subplots(columns, columns, figsize=(7, 7))
    for index, axis in enumerate(axes.flatten()):
        axis.imshow(patches[index].permute(1, 2, 0))
        axis.axis("off")
    logger.save_figure(figure, relative_path)


def save_positional_similarity(logger: RunLogger, pos_embed: torch.Tensor, relative_path: str) -> None:
    positions = F.normalize(pos_embed.detach().cpu().squeeze(0)[1:], dim=-1)
    similarity = positions @ positions.T
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(similarity, cmap="viridis", vmin=-1, vmax=1)
    axis.set_title("positional embedding similarity")
    figure.colorbar(image, ax=axis)
    logger.save_figure(figure, relative_path)


def save_cls_attention(logger: RunLogger, attention: torch.Tensor, image: torch.Tensor, patch_size: int, relative_path: str) -> None:
    attention_map = attention.detach().cpu()[0].mean(dim=0)[0, 1:]
    patches_per_side = int(attention_map.numel() ** 0.5)
    attention_map = attention_map.view(1, 1, patches_per_side, patches_per_side)
    attention_map = F.interpolate(attention_map, scale_factor=patch_size, mode="nearest")[0, 0]
    image = denormalize(image.unsqueeze(0))[0]
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.imshow(image.permute(1, 2, 0))
    axis.imshow(attention_map, alpha=0.45, cmap="magma")
    axis.axis("off")
    axis.set_title("CLS attention")
    logger.save_figure(figure, relative_path)


def save_patch_filters(logger: RunLogger, conv_weight: torch.Tensor, relative_path: str, count: int = 16) -> None:
    weights = conv_weight.detach().cpu()
    selected = weights[weights.flatten(1).var(dim=1).argsort(descending=True)[:count]]
    selected = selected - selected.amin(dim=(1, 2, 3), keepdim=True)
    selected = selected / selected.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    columns = int(count**0.5)
    figure, axes = plt.subplots(columns, columns, figsize=(7, 7))
    for index, axis in enumerate(axes.flatten()):
        axis.imshow(selected[index].permute(1, 2, 0))
        axis.axis("off")
    logger.save_figure(figure, relative_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a tiny run folder with metrics, plots, samples, and a checkpoint.")
    parser.add_argument("--run-root", default="runs", help="Directory where the smoke run folder will be created.")
    parser.add_argument("--run-id", default=None, help="Optional explicit run id.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_id = args.run_id or timestamped_run_id("smoke", "fakeimages", "minivit", args.seed)
    logger = RunLogger(Path(args.run_root) / run_id, run_id=run_id)
    logger.capture_command()
    logger.capture_environment()
    logger.capture_git()
    logger.write_notes_template()

    config = ViTConfig(d_model=48, num_heads=3, ffn_dim=96, num_layers=2, dropout=0.0, attention_dropout=0.0)
    num_classes = 10
    dataset = make_synthetic_dataset(size=32, image_size=config.image_size, num_classes=num_classes)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = ViTForImageClassification(config, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(parameter_groups_for_weight_decay(model, 0.05), lr=5e-4)
    criterion = make_cross_entropy(label_smoothing=0.0)
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=args.max_steps, peak_lr=5e-4)
    logger.write_json(
        "config.json",
        {
            "model_config": config,
            "num_classes": num_classes,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "parameters": count_parameters(model),
            "device": str(device),
        },
    )

    first_images, first_labels = next(iter(loader))
    save_image_grid(logger, first_images, first_labels, "samples/train_grid.png")
    save_patch_grid(logger, first_images[0], config.patch_size, "samples/patch_grid.png")

    lr_values = [group["lr"] for group in optimizer.param_groups]
    figure, axis = plt.subplots(figsize=(6, 3))
    axis.bar(range(len(lr_values)), lr_values)
    axis.set_title("optimizer learning rates at start")
    axis.set_xlabel("param group")
    axis.set_ylabel("lr")
    logger.save_figure(figure, "plots/lr_start.png")

    start = time.perf_counter()
    train_metrics = train_one_epoch(
        model,
        loader,
        optimizer,
        criterion,
        device,
        scheduler=scheduler,
        max_steps=args.max_steps,
    )
    wall_time = time.perf_counter() - start
    eval_metrics = evaluate(model, val_loader, criterion, device)
    checkpoint_path = logger.checkpoint_dir / "artifact_smoke.pt"
    save_checkpoint(
        checkpoint_path,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        config=config,
        train=train_metrics,
        val=eval_metrics,
        run_id=run_id,
    )

    rows = []
    for split, metrics in (("train", train_metrics), ("val", eval_metrics)):
        row = {
            "phase": "smoke",
            "dataset": "fakeimages",
            "model": "minivit",
            "seed": args.seed,
            "epoch": 0,
            "step": args.max_steps,
            "split": split,
            "loss": metrics["loss"],
            "top1": metrics["top1"],
            "top5": metrics["top5"],
            "lr": metrics["lr"],
            "batch_size": args.batch_size,
            "wall_time_sec": wall_time,
            "checkpoint_path": str(checkpoint_path),
        }
        rows.append(row)
        logger.append_metric(row)

    logger.save_figure(plot_metric_history(rows, "loss", "artifact smoke loss"), "plots/loss.png")
    logger.save_figure(plot_metric_history(rows, "top1", "artifact smoke top-1"), "plots/top1.png")

    model.eval()
    with torch.no_grad():
        trace = model.encoder(first_images[:1].to(device), return_attentions=True)
    save_positional_similarity(logger, model.encoder.pos_embed, "plots/positional_similarity.png")
    save_cls_attention(logger, trace["attentions"][-1], first_images[0], config.patch_size, "plots/cls_attention.png")
    save_patch_filters(logger, model.encoder.patch_embed.proj.weight, "plots/patch_filters.png")

    print(f"artifact smoke run complete: {logger.run_dir}")


if __name__ == "__main__":
    main()