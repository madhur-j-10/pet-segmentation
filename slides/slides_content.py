"""Slide content for scripts/make_slides.py: about 15 minutes, 18 main slides.

Each slide is a dict. Text passes through `fill`, so {{placeholders}} turn into numbers
from results/ (same values as the report). Speaker notes are in "notes".
"""


def build_slides(ctx):
    f = ctx["fill"]
    H = ctx["helpers"]
    box, arrow, textbox, In = H["box"], H["arrow"], H["textbox"], H["Inches"]
    C = H["colors"]
    res, cfg = ctx["res"], ctx["cfg"]
    names = cfg["display_names"]

    # ---------------- custom drawings ---------------- #
    def pipeline(s, _):
        steps = [("Oxford-IIIT Pet", "7,349 images\n37 breeds"), ("Preprocess", "resize 256²\ntrimap → 3 classes"),
                 ("Augment", "crop · flip\nrotate · jitter"), ("Model", "Baseline CNN\nU-Net/ResNet-18"),
                 ("Loss", "CE · Dice\nCE + Dice"), ("Evaluate", "IoU · Dice · Acc\nPrec · Recall")]
        w, h, gap, y = In(1.75), In(1.35), In(0.27), In(2.0)
        x0 = In(0.65)
        for i, (t, d) in enumerate(steps):
            x = x0 + i * (w + gap)
            box(s, x, y, w, h, f"{t}\n{d}", size=15, bold=True)
            if i:
                arrow(s, x - gap + In(0.02), y + h // 2, x - In(0.02), y + h // 2)
        textbox(s, In(0.65), In(3.75), In(12), In(3.0), [
            "Same split, seed, input size, epochs and optimiser for every run: **only one factor changes per ablation**",
            "Model selection on the **validation** set (best val mIoU); the test set is used once, at the end",
            "Mixed precision + memory-mapped uint8 cache → whole study runs on one free Colab T4 GPU",
        ], size=18, bullets=True, spacing=10)

    def baseline_arch(s, _):
        y, h = In(2.15), In(1.1)
        enc = [("Input", "3×256²"), ("Conv×2+Pool", "32 · 128²"), ("Conv×2+Pool", "64 · 64²"),
               ("Conv×2+Pool", "128 · 32²"), ("Conv×2+Pool", "256 · 16²"), ("Bottleneck", "512 · 16²")]
        dec = [("UpConv", "256 · 32²"), ("UpConv", "128 · 64²"), ("UpConv", "64 · 128²"),
               ("UpConv", "32 · 256²"), ("1×1 Conv", "3 classes")]
        w, gap = In(1.72), In(0.3)
        for i, (t, d) in enumerate(enc):
            x = In(0.65) + i * (w + gap)
            box(s, x, y, w, h, f"{t}\n{d}", size=13, bold=True)
            if i:
                arrow(s, x - gap, y + h // 2, x, y + h // 2)
        y2 = y + h + In(0.75)
        for i, (t, d) in enumerate(dec):
            x = In(0.65) + (5 - i) * (w + gap)
            box(s, x, y2, w, h, f"{t}\n{d}", size=13, bold=True, fill=C["WHITE"])
            if i:
                arrow(s, x + w + gap, y2 + h // 2, x + w, y2 + h // 2)
        arrow(s, In(0.65) + 5 * (w + gap) + w // 2, y + h, In(0.65) + 5 * (w + gap) + w // 2, y2)
        textbox(s, In(0.65), In(5.35), In(12), In(1.6), [
            f"Plain encoder–decoder FCN trained **from scratch**: {res['baseline_ce_aug']['params_m']:.1f} M parameters" if "baseline_ce_aug" in res else "Plain encoder–decoder FCN trained from scratch",
            "**No skip connections**: all spatial detail must pass through the 16×16 bottleneck → blurry boundaries",
        ], size=18, bullets=True)

    def unet_arch(s, _):
        # U-shape: encoder column going down on the left, decoder going up on the right,
        # horizontal skip connections between stages of equal resolution.
        enc = ["ResNet stem · 64 ch · 1/2", "layer1 · 64 ch · 1/4", "layer2 · 128 ch · 1/8",
               "layer3 · 256 ch · 1/16", "layer4 · 512 ch · 1/32"]
        dec = ["Dec /2 · 64 ch", "Dec /4 · 64 ch", "Dec /8 · 128 ch", "Dec /16 · 256 ch"]
        w, h, y0, dy, step = In(2.45), In(0.56), In(1.6), In(0.74), In(0.35)
        xe = lambda r: In(0.7) + r * step
        xd = lambda r: In(7.4) - r * step
        for r, t in enumerate(enc):
            box(s, xe(r), y0 + r * dy, w, h, t, size=13, bold=True)
            if r:
                arrow(s, xe(r - 1) + w // 2, y0 + (r - 1) * dy + h, xe(r - 1) + w // 2, y0 + r * dy)
        for r, t in enumerate(dec):
            box(s, xd(r), y0 + r * dy, w, h, t, size=13, bold=True, fill=C["WHITE"])
            if r:
                arrow(s, xd(r) + w // 2, y0 + r * dy, xd(r) + w // 2, y0 + (r - 1) * dy + h)
            # skip connection from the encoder stage of the same resolution
            arrow(s, xe(r) + w, y0 + r * dy + h // 2, xd(r), y0 + r * dy + h // 2, color=C["ACCENT"])
        # bottleneck -> first decoder block
        arrow(s, xe(4) + w, y0 + 4 * dy + h // 2, xd(3) + w // 2, y0 + 3 * dy + h)
        # last decoder block -> output
        box(s, xd(0) + w + In(0.45), y0, In(2.5), h, "Dec /1 + 1×1 conv → 3 classes", size=13, bold=True, fill=C["WHITE"])
        arrow(s, xd(0) + w, y0 + h // 2, xd(0) + w + In(0.45), y0 + h // 2)
        textbox(s, In(10.0), y0 + dy, In(2.9), In(0.6), ["Blue arrows = skip connections (concatenate)"],
                size=13, color=C["ACCENT"], bold=True)
        textbox(s, In(10.0), y0 + dy + In(0.65), In(2.9), In(2.2), [
            "Decoder block:", "- bilinear upsample ×2", "- concat skip features", "- 2 × (3×3 conv, BN, ReLU)"],
            size=14, bullets=True, spacing=4)
        textbox(s, In(0.65), In(5.4), In(12), In(1.5), [
            (f"Encoder: **ImageNet-pretrained ResNet-18** (residual blocks), fine-tuned at lr × 0.1  ·  "
             f"{res['unet_ce_aug']['params_m']:.1f} M parameters") if "unet_ce_aug" in res else
            "Encoder: **ImageNet-pretrained ResNet-18** (residual blocks), fine-tuned at lr × 0.1",
            "Skips carry high-resolution edges straight to the decoder; pretraining gives strong features from only ~3k images",
        ], size=17, bullets=True)

    # ---------------- tables ---------------- #
    order = [n for n in cfg["experiments"] if n in res]
    main_rows = [["Model", "mIoU", "mDice", "Pixel acc.", "Precision", "Recall", "IoU pet", "IoU border"]]
    for n in order:
        t = res[n]["test"]
        main_rows.append([names[n], f"{t['miou']:.3f}", f"{t['mdice']:.3f}", f"{t['pixel_acc']:.3f}",
                          f"{t['mprecision']:.3f}", f"{t['mrecall']:.3f}",
                          f"{t['per_class']['pet']['iou']:.3f}", f"{t['per_class']['border']['iou']:.3f}"])
    exp_rows = [["Run", "Model", "Loss", "Augmentation", "Ablation"],
                ["baseline_ce_aug", "Baseline CNN", "CE", "yes", "A1, A2"],
                ["baseline_ce_noaug", "Baseline CNN", "CE", "no", "A2"],
                ["unet_ce_aug", "U-Net/ResNet-18", "CE", "yes", "A1, A2, A3"],
                ["unet_ce_noaug", "U-Net/ResNet-18", "CE", "no", "A2"],
                ["unet_dice_aug", "U-Net/ResNet-18", "Dice", "yes", "A3"],
                ["unet_combined_aug", "U-Net/ResNet-18", "CE + Dice", "yes", "A3"]]

    return [
        # 1 ------------------------------------------------------------------ #
        dict(layout="title", title=None,
             heading="Pet Image Segmentation Using Deep Learning",
             subheading="Baseline CNN vs. U-Net with a pretrained ResNet-18 encoder on Oxford-IIIT Pet",
             authors=["Madhur Jain (24ucs116)   ·   Pallav Surana (24ucc187)", "Deep Learning: Course Project, December 2026"],
             notes="""Introduce the group and the topic. One sentence: we label every pixel of a pet photo as
background, pet or border, compare a simple baseline with an improved U-Net, and run three ablation studies.
(~30 s)"""),
        # 2 ------------------------------------------------------------------ #
        dict(section="Problem", title="Problem: label every pixel",
             layout="bullets_image", image="dataset_examples.png", split=0.40,
             bullets=["**Semantic segmentation**: assign each pixel a class instead of one label per image",
                      "3 classes from the dataset's trimaps: **background**, **pet**, **border** (uncertain outline)",
                      "Hard because of: 37 breeds of very different shape and fur, cluttered scenes, small/occluded pets",
                      "Uses: photo editing / background removal, pet monitoring, a standard benchmark for segmentation models"],
             notes="""Explain classification vs. segmentation. The border class is a thin band the annotators marked as
uncertain; we keep it as its own class, which makes the task harder than plain foreground/background.
Mention real uses. (~1 min)"""),
        # 3 ------------------------------------------------------------------ #
        dict(section="Dataset", title="Oxford-IIIT Pet dataset",
             layout="bullets_image", image="class_distribution.png", split=0.5,
             bullets=[f("7,349 images, 37 breeds (12 cat, 25 dog), pixel-level trimaps (Parkhi et al., 2012)"),
                      f("Official trainval list split 85/15 by breed → **{{n_train}} train / {{n_val}} validation**"),
                      f("Official test list → **{{n_test}} test images**, used only once at the end"),
                      f("Class imbalance: background {{share_bg:.1f}}%, pet {{share_pet:.1f}}%, border only {{share_border:.1f}}% of pixels"),
                      "Downloaded with MD5 verification; resized to 256×256 and cached as uint8"],
             notes="""Give the numbers. Stress that we never tune on the test set: the split is stratified by breed and
the test list is the official one. The border class is rare, which matters later for the loss-function
ablation. (~1 min)"""),
        # 4 ------------------------------------------------------------------ #
        dict(section="Methodology", title="Preprocessing and data augmentation",
             layout="image", image="augmentation_examples.png",
             caption="Random resized crop (scale 0.5–1) · horizontal flip · rotation ±15° (p = 0.3) · colour jitter; masks use nearest-neighbour",
             notes="""Images resized to 256×256 with bilinear interpolation, masks with nearest neighbour so labels are
never mixed. Augmentation is applied on the fly only to training images; geometric transforms are applied
identically to the image and mask (torchvision v2), colour jitter only to the image. ImageNet normalisation. (~45 s)"""),
        # 5 ------------------------------------------------------------------ #
        dict(section="Methodology", title="Pipeline and experimental protocol", layout="none", custom=pipeline,
             notes="""Walk through the pipeline left to right. Key point for credibility: every run shares the split,
seed, image size, number of epochs and optimiser, so each ablation changes exactly one factor. Checkpoints
are selected on validation mIoU. (~1 min)"""),
        # 6 ------------------------------------------------------------------ #
        dict(section="Architecture", title="Baseline: encoder–decoder CNN (no skips)", layout="none", custom=baseline_arch,
             notes="""The baseline is a classic fully convolutional encoder–decoder trained from scratch. Four
conv-conv-pool stages bring 256×256 down to 16×16; transposed convolutions bring it back. Without skip
connections, the fine detail lost by pooling cannot be recovered, so we expect coarse boundaries. (~1 min)"""),
        # 7 ------------------------------------------------------------------ #
        dict(section="Architecture", title="Improved: U-Net with ResNet-18 encoder", layout="none", custom=unet_arch,
             notes="""Three differences from the baseline: (1) skip connections from every encoder stage to the decoder,
which recover sharp edges; (2) residual blocks, which make a deeper encoder trainable; (3) ImageNet
pretraining, which gives good features although we only have about 3k training images. The encoder learns
at one tenth of the decoder's learning rate. (~1 min)"""),
        # 8 ------------------------------------------------------------------ #
        dict(section="Experiments", title="Training setup and the six runs", layout="table", rows=exp_rows,
             col_w=[2.6, 2.6, 1.6, 1.8, 1.6], size=15,
             caption=["AdamW (lr 1e-3, encoder 1e-4, wd 1e-4), 1 warm-up epoch + cosine decay, 30 epochs, batch 16, 256 px, AMP, seed 42",
                      "Metrics over all test pixels: IoU, Dice, pixel accuracy, precision, recall (per class and mean of 3 classes)"],
             notes="""Six runs cover three ablations: A1 architecture (baseline vs U-Net), A2 augmentation (on both
models, so we see whether its effect depends on the model), A3 loss function (CE, Dice, CE+Dice on U-Net).
Mean metrics are the unweighted average over the three classes, so the small border class counts as much
as the background. (~1 min)"""),
        # 9 ------------------------------------------------------------------ #
        dict(section="Results", title="Test-set results: all experiments", layout="table", rows=main_rows,
             col_w=[3.6, 1.2, 1.2, 1.3, 1.3, 1.2, 1.2, 1.3], size=14, bold_max=(1, 2, 3, 4, 5, 6, 7),
             caption=[f("Best model by validation mIoU: **{{best.name}}**: test mIoU {{best.miou}}, pet IoU {{best.pet_iou}}"),
                      f("Pixel accuracy is high for all models because background dominates; mIoU and border IoU separate them")],
             notes=f("""Read the table from the bottom line: the best run is {{best.name}} with test mIoU {{best.miou}}.
All four U-Net runs beat both baselines on every metric. Pixel accuracy only ranges 0.89–0.94, while border
IoU ranges 0.49–0.63: pixel accuracy hides the differences, which is why we report IoU and Dice per class.
The three U-Net loss variants are within 0.004 mIoU of each other. (~1 min)""")),
        # 10 ----------------------------------------------------------------- #
        dict(section="Ablation 1", title="Baseline CNN vs. U-Net/ResNet-18", layout="two_images",
             images=["bars_A1_architecture.png", "curves_A1_architecture.png"],
             caption=f("U-Net/ResNet-18 vs. baseline (both CE + aug): mIoU {{gain_arch.miou:+.3f}}, border IoU {{gain_arch.border_iou:+.3f}}"),
             notes=f("""The architecture gives the largest gain: mIoU changes by {{gain_arch.miou:+.3f}}. This is the largest
effect in the study. The learning curves show the pretrained U-Net at 0.74 validation mIoU after ONE epoch,
which is what the baseline reaches after all 30. The baseline is still improving at epoch 30. Border IoU
gains most ({{gain_arch.border_iou:+.3f}}) because skip connections preserve edges. (~1 min)""")),
        # 11 ----------------------------------------------------------------- #
        dict(section="Ablation 2", title="With vs. without data augmentation", layout="two_images",
             images=["bars_A2_augmentation.png", "augmentation_generalisation_gap.png"],
             caption=f("Augmentation: baseline mIoU {{gain_aug_base.miou:+.3f}}, U-Net mIoU {{gain_aug_unet.miou:+.3f}}"),
             notes=f("""Augmentation changes baseline mIoU by {{gain_aug_base.miou:+.3f}} and U-Net mIoU by
{{gain_aug_unet.miou:+.3f}}. It helps both, and the scratch baseline more, since the pretrained encoder already knows
many invariances. Right plot: without augmentation (grey) training loss keeps falling to ~0.06–0.08 while
validation loss rises after about epoch 10, which is clear overfitting. With augmentation the curves stay close. (~1 min)""")),
        # 12 ----------------------------------------------------------------- #
        dict(section="Ablation 3", title="Loss functions: CE vs. Dice vs. CE + Dice", layout="two_images",
             images=["bars_A3_loss.png", "per_class_iou.png"],
             caption=f("vs. CE: Dice mIoU {{gain_dice.miou:+.3f}} (border {{gain_dice.border_iou:+.3f}}); CE + Dice mIoU {{gain_comb.miou:+.3f}} (border {{gain_comb.border_iou:+.3f}})"),
             notes=f("""CE treats every pixel equally, so the rare border class contributes little to the loss. Dice
measures overlap per class and averages over classes, so the border class gets equal weight. Results: Dice
changes mIoU by {{gain_dice.miou:+.3f}} and CE+Dice by {{gain_comb.miou:+.3f}} relative to CE; both raise border IoU and recall,
CE keeps a slightly higher pet IoU. Be honest: differences this small (<0.004) are within single-seed noise;
the best run on validation (CE+Dice) and on test (Dice) differ. (~1 min)""")),
        # 13 ----------------------------------------------------------------- #
        dict(section="Results", title="Predicted segmentation masks (test images)", layout="image",
             image="qualitative_predictions.png",
             caption="Randomly chosen test images; overlay: blue = pet, yellow = border",
             notes="""Six randomly chosen test images, not hand-picked. Compare the baseline's coarser masks with the
U-Net's sharper outlines, e.g. the basset hound (0.68 → 0.94) and the Saint Bernard's legs. The per-image pet IoU is shown under each prediction. (~1 min)"""),
        # 14 ----------------------------------------------------------------- #
        dict(section="Failure analysis", title="Failure cases: the 6 worst test images", layout="image",
             image="failure_cases.png",
             caption=f("Lowest pet IoU for {{best.name}}. 4 of 6 have an empty ground-truth mask (label errors); only {{frac_below_05:.1f}}% of test images score < 0.5"),
             notes="""Key finding: most of the six worst cases are LABEL errors. For the wheaten terrier, both Saint Bernards
and the keeshond the official trimap has no pet pixels at all (we checked the raw files; 7 test images are
like this). The model actually finds the dog, but scores IoU 0. The Maine Coon's trimap marks only a strip
as pet. The genuine failure is the tiny miniature pinscher on the rocks, which is almost missed. (~1 min)"""),
        # 15 ----------------------------------------------------------------- #
        dict(section="Failure analysis", title="Limitations: what makes images hard", layout="two_images",
             images=["pet_size_vs_iou.png", "per_breed_pet_iou.png"],
             caption=f("Smallest 10% of pets: IoU {{small_pet_iou:.2f}} vs. largest 10%: {{large_pet_iou:.2f}}  ·  cats {{cat_iou:.3f}} vs. dogs {{dog_iou:.3f}}"),
             notes=f("""Performance depends strongly on how much of the image the pet covers: mean pet IoU is
{{small_pet_iou:.2f}} for the smallest 10% of pets and {{large_pet_iou:.2f}} for the largest 10%. Hardest breeds:
{{worst_breeds}}. Other limitations: single seed, fixed 256 px square input, ambiguous border labels, a few wrong test labels. (~1 min)""")),
        # 16 ----------------------------------------------------------------- #
        dict(section="Contributions", title="Contributions",
             bullets=["Reproducible PyTorch pipeline: config-driven, seeded, resumable, one-click Colab notebook",
                      "Two architectures implemented from first principles: scratch encoder–decoder and U-Net with residual encoder",
                      "Dice and CE + Dice losses; confusion-matrix metrics (IoU, Dice, accuracy, precision, recall)",
                      "Three controlled ablations (architecture, augmentation, loss) with tables and curves",
                      "Failure analysis by object size, breed and species",
                      "Team: both members worked on the design and the experiments; split of work is listed in the report"],
             notes="""Summarise what we built and measured. Mention the division of work between the two members
(see the report's contributions section). (~45 s)"""),
        # 17 ----------------------------------------------------------------- #
        dict(section="Conclusion", title="Conclusion and future work",
             bullets=[f("**{{best.name}}** is best: test mIoU {{best.miou}}, pet IoU {{best.pet_iou}}, pixel accuracy {{best.acc}}"),
                      f("Skip connections + pretrained residual encoder: biggest gain (mIoU {{gain_arch.miou:+.3f}} over the baseline)"),
                      f("Augmentation: mIoU {{gain_aug_base.miou:+.3f}} (baseline), {{gain_aug_unet.miou:+.3f}} (U-Net)"),
                      "Loss choice matters little (≤ 0.004 mIoU); worst test cases are mostly annotation errors",
                      "Remaining genuine errors: small pets, thin structures, the ambiguous border band",
                      "Future: higher resolution, multi-seed runs, boundary-aware losses, stronger encoders (ResNet-50, ViT/SAM)"],
             notes="""Restate the main findings in one sentence each, then future work. Invite questions. (~1 min)"""),
        # 18 ----------------------------------------------------------------- #
        dict(section="", title="Thank you: questions?",
             bullets=["Code, configs, results and report: GitHub repository (see README)",
                      "References: Parkhi et al. 2012 (dataset) · Ronneberger et al. 2015 (U-Net) · He et al. 2016 (ResNet) · "
                      "Long et al. 2015 (FCN) · Milletari et al. 2016 (Dice loss)"],
             notes="Open the floor for questions. Backup viva slides follow."),
    ]
