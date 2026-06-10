# ViT From Scratch

This project builds a compact Vision Transformer end to end, with notebooks designed to make each step visible: image loading, patchification, token construction, Pre-LN transformer blocks, pre-training, fine-tuning, and evaluation against a CNN baseline. The first target is a mini-ViT on 64x64 images with 8x8 patches so every experiment runs quickly before scaling to longer A100 runs.

## Quick Start

```bash
uv sync --extra dev
uv run python scripts/smoke_check.py
uv run jupyter lab notebooks
```

## Project Map

- [dev/plan.md](dev/plan.md): the full learning plan.
- [src/vit_from_scratch](src/vit_from_scratch): reusable code for data, model components, training, and visualization.
- [notebooks](notebooks): one notebook per phase, built as re-runnable feel checks.
- [scripts/smoke_check.py](scripts/smoke_check.py): a cheap end-to-end sanity check for model shapes, loss, and gradients.

## Default Mini-ViT

- Image size: 64x64
- Patch size: 8x8
- Sequence length: 64 patch tokens + 1 CLS token
- Width: 192
- Layers: 6
- Heads: 3
- FFN width: 768

The intended first milestone is not paper-level accuracy. It is a model you can inspect from pixels to logits and later scale for GPU runs.