# ViT From Scratch — Implementation Plan

**Paper**: Dosovitskiy et al., "An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale" (2020)
**Goal**: Implement ViT, pre-train on a modest dataset, fine-tune on a downstream task, and **demonstrate the data-scale crossover effect against a CNN baseline**. Build deep intuition for every component.
**Hardware**: A100 40GB
**Tooling**: `uv`, PyTorch
**Project root**: `~/Desktop/projects_hamza/transformer/vit-from-scratch/`
**Prereq**: completed `attention-is-all-you-need` and `bert-from-scratch`. Heavy reuse — ViT is BERT's encoder with a new input layer.

---

## Guiding principles

1. **Feel, don't just run.** Same rule. After every step: shapes, ranges, plots, attention maps, sample predictions. The CV-specific failure mode is "loss is going down but the model learned nothing useful" — image data is forgiving. Visualizations catch this.
2. **No scope creep.** Stick to vanilla ViT. No DeiT distillation, no Swin windows, no masked image modeling (MAE), no DINO. Each is a separate project.
3. **From scratch, but reuse what you built.** Encoder layer, attention, FFN, GELU — pull from `bert-from-scratch`. New code is for ViT-specific pieces only (patch embedding, image data pipeline, the Pre-LN tweak).
4. **Contrast against BERT.** Patches vs word-pieces, Conv2d projection vs lookup embedding, Pre-LN vs Post-LN, supervised classification vs MLM+NSP, image augmentations vs no augmentations. Every difference is a rep — name it.
5. **The money plot is the crossover.** Most of the paper's importance lives in "ViT loses on small data, wins on big data." Don't skip Phase 6.
6. **One notebook per phase.** `.py` files hold production code. Notebooks are where you do feel-checks — visualize patches, plot positional embeddings, view attention heads, eyeball top-k predictions. If a feel check isn't in a notebook cell you can re-run, it doesn't exist.

---

## Dataset choice

**Pre-training (pick ONE)**:
- **Tiny-ImageNet** — 200 classes, 100K training images, 50×50 each (resize to 64×64). Good starter. A few hours pre-training on A100 produces useful representations.
- **ImageNet-100** — 100-class subset of ImageNet-1k, ~130K images at full resolution. Better representations but slower iteration.
- **CIFAR-100** — 100 classes, 50K images at 32×32. Use only if Tiny-ImageNet is too slow. Pre-training won't move much because the dataset is small.

**Recommendation**: Tiny-ImageNet. End-to-end first, then scale corpus only if needed.

**Fine-tuning**: **CIFAR-10**. Small (50K train), clean, lets you train a CNN baseline in minutes for direct comparison. Save Flowers/Pets/CIFAR-100 transfer for after end-to-end works.

**CNN baseline (for the crossover demo)**: a small ResNet (ResNet-18 or a custom 6-layer ConvNet). Trained on the same data with the same compute budget. This is the entire point of Phase 6.

---

## Scale choice

ViT-Base: 12 layers, hidden 768, 12 heads, ffn 3072, ~86M params. Pre-trained on JFT-300M for weeks.

You can't replicate this. **Don't try.** ViT's whole story is "needs massive data" — pre-training a real ViT-Base on Tiny-ImageNet would underperform a ResNet badly, which is the *expected* result and exactly what the paper would predict.

**First run on A100 40GB** (mini-ViT, fast iteration):
- 6 layers, hidden 192, 3 heads, ffn 768
- image size 64×64, patch size 8×8 → 64 patches per image
- ~3–5M params
- A few hours pre-training on Tiny-ImageNet → linear probe accuracy ~30–40% on CIFAR-10 (better than random, well below CNN baseline at this scale — this is **correct**, not a bug)

After end-to-end works, scale to ViT-Tiny (12 layers, hidden 192, ~5M params) or ViT-Small (12 layers, hidden 384, ~22M params). Full ViT-Base pre-training on a single A100 with no pre-training corpus at JFT scale is not realistic — accept it.

---

## Phase 0: Setup

**Notebook**: `phase0_setup.ipynb` — env smoke test, A100 memory inspection, single forward pass through the imported BERT encoder layer to confirm reuse works on a `(B, 65, d)` dummy input (64 patches + 1 CLS).

- [ ] `uv init`, deps: `torch`, `torchvision`, `datasets`, `tqdm`, `matplotlib`, `scikit-learn`, `Pillow`, `einops` (useful for patching)
- [ ] Verify CUDA, check A100 memory
- [ ] Short README stating the goal in one paragraph
- [ ] Import `multi_head_attention.py`, `feed_forward.py`, `encoder_layer.py`, `gelu.py` from `bert-from-scratch` (symlink or copy — your call)

**Feel check**: Forward a random `(B, 65, 192)` tensor through your imported encoder layer. It should work unchanged. ViT is the same encoder layer; only the input pipeline changes.

---

## Phase 1: Data pipeline

**Notebook**: `phase1_data.ipynb` — load Tiny-ImageNet, display 16 random images with class labels, take ONE image and visualize its patches as a grid (the "Image is Worth 16×16 Words" picture, recreated by you), show the same image after each augmentation, print final tensor shapes from the dataloader.

This is the phase that differs most from BERT. The input is images, and image augmentation matters way more than text augmentation did.

**Build**:
- [ ] Download Tiny-ImageNet (or pick from `torchvision.datasets`).
- [ ] Inspect raw structure: image counts per class, sample images, label format.
- [ ] **Image transforms** for pre-training:
  - Resize to 64×64 (Tiny-ImageNet is already close to this)
  - Random horizontal flip (50%)
  - Random crop with small padding (4 pixels)
  - Color jitter (mild)
  - Normalize with ImageNet mean/std
- [ ] **Image transforms** for evaluation:
  - Resize, center crop, normalize (no augmentation)
- [ ] DataLoader with appropriate batch size (start at 256 — A100 will handle much more for mini-ViT, but verify memory first).

**Feel checks**:
- Display 16 random training images with labels. Sanity-check that augmentations look reasonable (no upside-down faces unless that's a class, no extreme color shifts).
- Take ONE image. Manually chop it into 8×8 patches. Display as an 8×8 grid of the patches. Convince yourself this is what the model will see — a sequence of small image squares.
- Apply each augmentation in isolation to the same image. Plot original + 5 augmented versions. Does it still look like the right class?
- For one image, write down by hand: how many patches? What's the patch vector size? `(64 patches, 8*8*3 = 192 numbers each)`. Wire this number to what comes next in Phase 2.

**Done when**: dataloader yields `(images, labels)` with shapes `(B, 3, 64, 64)` and `(B,)`. You can reconstruct any image from its patches.

---

## Phase 2: Components from scratch

**Notebook**: `phase2_components.ipynb` — patch embedding equivalence check (Conv2d == manual patch + linear projection), learned positional embedding heatmap at init (random), CLS token shape inspection, single encoder layer forward, the no-mask perturbation test (every token influences every other token).

Re-use from `bert-from-scratch` where possible. New work is **bold**.

**Build**:
- [ ] **`patch_embedding.py`** — turn an image `(B, 3, 64, 64)` into a sequence `(B, 64, d_model)`.
  - Implement **two ways** and verify they give identical output:
    1. Manual: reshape into patches `(B, 64, 8*8*3)`, then linear layer `Linear(192, d_model)`.
    2. **The Conv2d trick**: `Conv2d(in_channels=3, out_channels=d_model, kernel_size=8, stride=8)`. One conv layer does patching + flattening + projection in a single fused op.
  - Use the Conv2d version in the actual model — it's the standard implementation.
- [ ] **`cls_token.py`** (or inline) — a learnable parameter of shape `(1, 1, d_model)`. Expand to `(B, 1, d_model)` and prepend to the patch sequence → `(B, 65, d_model)`.
- [ ] **`positional_embedding.py`** — a learnable parameter of shape `(1, 65, d_model)`. Added to the sequence after CLS is prepended. **Learned, not sinusoidal** (like BERT). Note: there are 65 positions, not 64 — the CLS slot gets its own position vector.
- [ ] `multi_head_attention.py` — reuse from BERT. Must accept a pad mask (won't use one for ViT — images don't pad — but keep the interface consistent). **No causal mask** — bidirectional, like BERT.
- [ ] `feed_forward.py` + `gelu.py` — reuse from BERT.
- [ ] **`encoder_layer.py`** — *fork* from BERT. BERT uses **Post-LN** (LayerNorm after sub-layer + residual). ViT uses **Pre-LN** (LayerNorm before sub-layer). This is a real architectural difference, not a stylistic one — Pre-LN trains more stably for deeper models.

  ```
  # BERT (Post-LN):
  x = LayerNorm(x + Attention(x))
  x = LayerNorm(x + FFN(x))

  # ViT (Pre-LN):
  x = x + Attention(LayerNorm(x))
  x = x + FFN(LayerNorm(x))
  ```

  Implement Pre-LN. Add a final LayerNorm after the last encoder block (Pre-LN designs need this — the residual stream is never normalized otherwise).

**Feel checks**:
- **Patch embedding equivalence**: build the same patch embedding with both methods (manual reshape + linear, and Conv2d). Feed identical input. Outputs should be element-wise equal (up to floating point). If not, your reshape order is wrong.
- Print shapes through the full input pipeline: `(B, 3, 64, 64)` → patch embed → `(B, 64, d)` → prepend CLS → `(B, 65, d)` → add positional → `(B, 65, d)`.
- Plot learned positional embeddings **before** training: random. Save this image. You'll compare against it after pre-training and the difference is striking.
- Forward random input through one ViT encoder layer (Pre-LN). Output shape == input shape.
- **No-causal-mask check**: perturb the CLS token at position 0. *Every* output position should change. Perturb a patch at position 5. *Every* output position should change. There's no causality — full bidirectional connectivity.

---

## Phase 3: Full model

**Notebook**: `phase3_model.ipynb` — full forward on a real batch with every intermediate shape printed, total param count, initial-loss sanity check (cross-entropy ≈ log(num_classes) at init), head architecture inspection, weight-tying check (NOT done in ViT — verify the MLP head is independent of the patch embedding).

**Build**:
- [ ] `vit.py` — `ViTEncoder` = patch_embed + cls_token + positional_embed + N stacked Pre-LN encoder layers + final LayerNorm. Returns `(B, 65, d)`.
- [ ] **`pretraining_head.py`** — small MLP for pre-training: `Linear(d → d) → tanh → Linear(d → num_pretrain_classes)`. Operates on the CLS output only (`output[:, 0, :]`). **Hidden size stays at d** — no 4× expansion. This is the *pretraining head*, analogous to BERT's NSP head pattern, not to the FFN inside encoder blocks.
- [ ] **`classification_head.py`** — single linear layer for fine-tuning: `Linear(d → num_classes)`. No hidden layer, no activation. Operates on CLS output. This is what replaces the pretraining head at transfer time.
- [ ] `ViTForPretraining` — `ViTEncoder` + `pretraining_head`. Returns logits `(B, num_pretrain_classes)`.
- [ ] Print total param count. For mini-ViT: ~3–5M.

**Feel checks**:
- Forward a real batch. **Print every intermediate shape**: input → patch embed → after CLS prepend → after positional add → after each encoder block → CLS slice → MLP head → logits.
- With untrained weights:
  - Pre-training loss should be ≈ log(num_classes). For Tiny-ImageNet (200 classes) ≈ 5.3.
  - If it's way off, head init or label encoding is wrong.
- Inspect head architecture explicitly. Pretraining head has 2 linears with tanh between. Fine-tuning head will have 1 linear. Both apply to CLS only. Convince yourself you understand which is which.
- **Contrast with BERT**: BERT's MLM head ties its output projection to the input token embedding. ViT has no analog — the patch embedding is a Conv2d, and there's no token vocabulary to project back to. The pretraining head is fully independent. Verify this in your code.

---

## Phase 4: Pre-training

**Notebook**: `phase4_pretraining.ipynb` — LR schedule plot (cosine) next to BERT's linear schedule, overfit-one-batch run with loss + accuracy curves, overfit-10-batches run. After full training kicks off, this notebook becomes the live dashboard: load latest checkpoint, plot training/val loss, plot validation top-1 accuracy, visualize learned positional embeddings (compare to the random one from Phase 2), visualize attention from layers 0 / middle / last on a fixed example, plot first-layer patch projection filters (should resemble edge/color detectors as training progresses).

**Build**:
- [ ] Optimizer: **AdamW**, β=(0.9, 0.999), eps=1e-8, weight_decay=0.05 (ViT uses higher weight decay than BERT). **Exclude bias, LayerNorm, CLS token, and positional embeddings from weight decay** — the standard trick.
- [ ] LR schedule: **linear warmup → cosine decay** (ViT uses cosine; BERT used linear — contrast this). Peak LR 5e-4 for mini-ViT. Warmup 5% of total steps.
- [ ] **Label smoothing** (0.1). ViT uses it; BERT doesn't. Smooths the one-hot target to reduce overconfidence.
- [ ] Loss: cross-entropy on the CLS classification logits. Single task — no multi-loss balancing like BERT had with MLM+NSP.
- [ ] Training loop. Log per-step: loss, top-1 accuracy, top-5 accuracy, LR, grad norm, samples/sec.

**Feel checks before full training**:
- Plot the cosine LR schedule for the planned step count. Stare at it next to BERT's linear schedule. Note how cosine decays smoothly to zero vs linear decay's straight line.
- **Overfit one batch**: 500 steps, no augmentation, no dropout, no label smoothing. Loss → near zero. Top-1 → ~1.0. **If not, stop and debug.** Likely culprits: shape mismatch in patch embedding, wrong slice for CLS, label indexing off by one.
- Overfit ~10 batches. Same expectation.

**Full pre-training**:
- [ ] Pre-train for a few hours on Tiny-ImageNet. Save checkpoints every N steps. Track validation accuracy on Tiny-ImageNet's val split.
- [ ] Watch training and validation loss. Validation should improve smoothly. If validation diverges from training, you're overfitting — augmentation is too weak.

**Feel checks during training**:
- Plot loss and validation accuracy curves.
- Every checkpoint, run these visualizations on a fixed batch of 4 images:
  - **Attention maps**: pick one image, plot attention from CLS to all 64 patches in the last layer, as an 8×8 heatmap overlaid on the image. Should focus on the object as training progresses.
  - **Positional embedding similarity matrix**: for each of the 65 positions (skip CLS or include it), compute cosine similarity with all others. Plot as 64×64 (or 65×65) heatmap. **At init**: noise. **After training**: clear 2D structure — positions in the same row/column should be more similar, nearby positions more similar than far ones. This is the model rediscovering 2D structure from 1D position information. Make sure you see this — it's the single most beautiful signal in the project.
  - **First-layer patch projection filters**: the Conv2d weights at the very first layer have shape `(d, 3, 8, 8)`. Pick the top 16 by variance and display as 8×8 RGB images. After training, these should look like edge detectors, color blobs, and texture patterns — the model independently rediscovered Gabor-like filters.
- Run fixed validation images through and print top-5 predictions. Watch them go from noisy → confident → correct.

---

## Phase 5: Fine-tuning on CIFAR-10

**Notebook**: `phase5_finetune.ipynb` — load CIFAR-10 and display sample images, three fine-tune runs side by side: (a) pre-trained mini-ViT fully fine-tuned, (b) pre-trained mini-ViT linear-probe only, (c) random-init mini-ViT fully fine-tuned. Dev-accuracy curves on the same plot. End the notebook with predictions on a held-out batch from all three models — read them.

**Build**:
- [ ] Load CIFAR-10 from `torchvision`. Resize 32×32 → 64×64 to match pre-training input size. Use the same normalization stats.
- [ ] **Replace the pretraining head with a fresh classification head**: `Linear(d → 10)`. The pretraining head (2-layer MLP, 200-way output) is discarded entirely.
- [ ] Three fine-tune modes:
  - **Full fine-tune (pre-trained)**: load pre-training checkpoint, replace head, train everything. LR 1e-4, cosine schedule, 10 epochs, batch 256.
  - **Linear probe (pre-trained)**: load pre-training checkpoint, replace head, **freeze backbone** (`requires_grad_(False)` on encoder), train only the new head. LR 1e-3 (higher because only one layer is training), 10 epochs.
  - **Full fine-tune (random init)**: same model architecture, **no pre-training**, train from scratch on CIFAR-10. LR 1e-4, cosine schedule, 10 epochs. This is the random-init baseline.

**Feel checks**:
- **The key contrast rep**: plot the three dev-accuracy curves on the same axes. Expected ordering:
  - Random init: lowest (no pre-training help, small dataset, no inductive bias). May plateau around 50–70%.
  - Linear probe pre-trained: middle (representations are reused, but no adaptation). Should beat random init clearly.
  - Full fine-tune pre-trained: highest (representations + adaptation). Should beat both.
  - **Stare at the gap between random-init and linear-probe.** That gap is the value of pre-training. It's the ViT analog of the pre-trained-vs-random-init plot from your BERT project.
- Predict on a handful of hand-chosen CIFAR-10 images (one per class, ideally tricky ones). Read predictions from all three models.
- Visualize CLS attention on a CIFAR-10 image from the fully-fine-tuned model. Does it focus on the object?

---

## Phase 6: Evaluation — the data-scale crossover demo

**Notebook**: `phase6_crossover.ipynb` — the money plot. Train ViT and a CNN baseline on increasingly large subsets of Tiny-ImageNet and compare. This is the whole point of the paper rendered as an experiment you can run.

**The setup**:
- [ ] Take Tiny-ImageNet. Create subsets of sizes `[5K, 10K, 25K, 50K, 100K]` images (sampled to maintain class balance).
- [ ] For each subset:
  - Train mini-ViT from scratch (no pre-training, no transfer) for a fixed compute budget.
  - Train a small CNN (e.g., ResNet-18 from `torchvision`, randomly initialized, or a custom 6-layer ConvNet matched to ViT's param count) on the same data with the same compute budget.
  - Record validation top-1 accuracy for both.
- [ ] Plot: x-axis = training set size (log scale), y-axis = validation accuracy, two curves (ViT and CNN).

**The expected finding**:
- At small training sizes (5K, 10K), the CNN wins clearly. ViT has no inductive bias to lean on.
- As training size grows, ViT closes the gap. Whether it actually crosses the CNN at 100K depends on luck and tuning — at this scale you usually see ViT *closing the gap* rather than crossing it. The paper's actual crossover happens above 14M images. You're demonstrating the *direction* of the effect, not replicating the absolute crossover.

**This is the paper's central finding made tactile.** Even if you don't see a clean crossover, you'll see CNNs winning hard at small scale and ViT catching up. That's the whole story.

**Additional evals**:
- [ ] Final CIFAR-10 dev accuracies from Phase 5: pre-trained full fine-tune, pre-trained linear probe, random-init baseline.
- [ ] Majority-class baseline on CIFAR-10 (~10%).
- [ ] Summary table: model size, pre-training corpus size, pre-training steps, fine-tune steps, wall-clock time, all accuracies.
- [ ] One-paragraph written analysis of why you're below paper numbers (corpus 3000× smaller than JFT-300M, model 20× smaller, no advanced augmentation like Mixup/CutMix/RandAugment, no extended schedule). Treat this notebook as the artifact you'd hand a colleague.

**Reference**: full ViT-Base pre-trained on JFT-300M, fine-tuned on CIFAR-10 → ~99.5%. Mini-ViT pre-trained on Tiny-ImageNet, fine-tuned on CIFAR-10 → 70–85% realistic. Understand *why* (corpus, model size, augmentation). Not "tune until it matches paper."

---

## Out of scope (resist adding these)

- DeiT (data-efficient training tricks, distillation token). Separate follow-up — and very relevant to your "I want ViT to work on small data" instincts.
- Swin Transformer, PVT, hierarchical ViTs.
- Self-supervised pre-training: MAE, DINO, SimCLR, MoCo. Huge topic, separate projects.
- Larger image sizes (224×224) — only if Tiny-ImageNet works first. The patch math scales linearly; the compute does not.
- 2D positional embeddings (the paper tested them and found 1D works fine — replicating this is a nice ablation but not on the critical path).
- Mixed precision — until FP32 works. Then switch and re-measure.
- Gradient checkpointing, gradient accumulation, FSDP. Single-A100 mini-ViT does not need these.
- Detection / segmentation downstream tasks. ViT-as-a-backbone for dense prediction is its own world.
- Full ViT-Base / ViT-Large pre-training. Not happening on a single A100 — mini-ViT is the deliverable.

---

## Definition of done

1. Can explain — without looking at the paper — why ViT needs more data than a CNN to reach the same accuracy, citing the three inductive biases CNNs have that ViT must learn from data.
2. Can explain the difference between the pre-training head (2-layer MLP, hidden size d, no expansion) and the fine-tuning head (single linear layer), and why the difference exists.
3. Can explain why ViT uses Pre-LN where BERT used Post-LN.
4. Have a pre-training loss + validation-accuracy curve showing real learning on Tiny-ImageNet.
5. Have a positional-embedding similarity heatmap that clearly shows 2D structure emerging from 1D learned embeddings.
6. Have first-layer patch projection filters visualized — they should look like edge/color detectors.
7. Have CIFAR-10 dev accuracy from the pre-trained mini-ViT (full fine-tune), the pre-trained mini-ViT (linear probe), and the random-init baseline — with the gaps explicitly reported.
8. Have the Phase 6 crossover plot — ViT vs CNN across training set sizes. Even if ViT doesn't fully catch up at 100K, the *direction* of the curves tells the paper's central story.

---

## Cheat sheet of differences from BERT (memorize these)

| Component | BERT | ViT |
|---|---|---|
| Input | Token IDs | Image patches |
| Input embedding | Lookup table | Conv2d (or linear on flattened patches) |
| Positional embedding | Learned, 1D over tokens | Learned, 1D over patch positions |
| Segment embedding | Yes (for NSP) | No (single "segment") |
| Encoder LayerNorm placement | Post-LN | Pre-LN |
| Activation | GELU | GELU |
| Pre-training objective | MLM + NSP (self-supervised) | Supervised classification |
| Pre-training data | Text corpus | Labeled image corpus |
| Pre-training head | 2-layer MLP (MLM) + Linear→tanh→Linear (NSP) | Linear → tanh → Linear (small MLP) |
| Fine-tuning head | Single linear on CLS | Single linear on CLS |
| Weight tying | MLM head ties to input embedding | None — patch embedding has no analog |
| LR schedule | Linear warmup → linear decay | Linear warmup → cosine decay |
| Weight decay | 0.01 | 0.05 |
| Label smoothing | No | Yes (0.1) |
| Heavy augmentation | No | Yes (flips, crops, color jitter) |

If you can answer "why this difference exists" for each row, you own both papers.