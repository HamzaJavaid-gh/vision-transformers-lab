from __future__ import annotations

import math

import torch

from vit_from_scratch.config import ViTConfig
from vit_from_scratch.patch_embedding import (
    ConvPatchEmbedding,
    ManualPatchEmbedding,
    copy_manual_weights_to_conv,
)
from vit_from_scratch.utils import count_parameters, describe_device, get_device, set_seed
from vit_from_scratch.vit import ViTForPretraining


def main() -> None:
    set_seed(1337)
    device = get_device()
    config = ViTConfig(dropout=0.0, attention_dropout=0.0)
    images = torch.randn(4, 3, config.image_size, config.image_size, device=device)
    labels = torch.randint(0, 200, (4,), device=device)

    manual = ManualPatchEmbedding(
        config.image_size,
        config.patch_size,
        config.in_channels,
        config.d_model,
    ).to(device)
    conv = ConvPatchEmbedding(
        config.image_size,
        config.patch_size,
        config.in_channels,
        config.d_model,
    ).to(device)
    copy_manual_weights_to_conv(manual, conv)
    max_diff = (manual(images) - conv(images)).abs().max().item()
    if max_diff > 1e-5:
        raise RuntimeError(f"patch embedding equivalence failed: max_diff={max_diff}")

    model = ViTForPretraining(config, num_classes=200).to(device)
    logits = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    expected_init_loss = math.log(200)

    print(f"device: {describe_device()}")
    print(f"patch embeddings: {tuple(conv(images).shape)}")
    print(f"logits: {tuple(logits.shape)}")
    print(f"loss: {loss.item():.3f} (random-label reference ~= {expected_init_loss:.3f})")
    print(f"parameters: {count_parameters(model):,}")
    print("smoke check passed")


if __name__ == "__main__":
    main()