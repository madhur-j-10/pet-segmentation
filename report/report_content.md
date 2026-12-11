% Source text of the report. Built into PDF by: python scripts/make_report.py
% {{key}} placeholders are filled from results/ (see values() in scripts/make_report.py).
% Lines starting with "% " are comments. Lines marked REVIEW are interpretations to check against the final numbers.
@title Pet Image Segmentation Using Deep Learning
@sub Baseline CNN vs. U-Net with a pretrained ResNet-18 encoder on the Oxford-IIIT Pet dataset
@sub **Madhur Jain (24ucs116) · Pallav Surana (24ucc187)**, Deep Learning Course Project, December 2026

**Abstract.** We study pixel-wise segmentation of cats and dogs into background, pet and border on the Oxford-IIIT Pet dataset. A plain encoder–decoder CNN trained from scratch is compared with a U-Net whose encoder is an ImageNet-pretrained ResNet-18. Three controlled ablations look at the architecture, data augmentation and the loss function (Cross-Entropy, Dice, CE + Dice), with six training runs on the same split and with the same budget. The best model by validation mIoU, **{{best.name}}**, reaches a test mIoU of **{{best.miou}}**, a pet IoU of {{best.pet_iou}} and a pixel accuracy of {{best.acc}} on the {{n_test}} official test images. The baseline CNN reaches a test mIoU of {{baseline_ce_aug.miou}}. We also analyse failure cases by object size, breed and species. Code, configurations and all results are in our GitHub repository.

## 1. Introduction

Semantic segmentation assigns a class label to every pixel of an image. It underlies applications such as photo editing (background removal), medical imaging and robotics. Image classification answers *what* is in the picture; segmentation also answers *where* it is, down to the outline of the object. Fully convolutional networks (FCN) [4] made end-to-end segmentation practical, and U-Net [2] added skip connections between encoder and decoder to recover fine spatial detail. Residual networks [3] pretrained on ImageNet are now a common choice of encoder, because they give strong features even when only a few thousand labelled images are available.

In this project we build a reproducible PyTorch pipeline for pet segmentation and measure how much each design choice contributes. Each ablation changes exactly one factor, and all models are trained under the same budget.

## 2. Problem Statement

Given an RGB photo of a cat or dog, predict a mask *M* ∈ {background, pet, border}^(H×W). The *border* class is the thin band around the animal that the dataset's annotators marked as uncertain; we keep it as a separate class rather than ignoring it, which makes the task harder. The goals are: (i) to build a baseline and an improved model; (ii) to evaluate them with IoU, Dice, pixel accuracy, precision and recall; (iii) to explain the differences with at least three ablation studies; (iv) to analyse when and why the models fail.

## 3. Dataset and Preprocessing

The Oxford-IIIT Pet dataset [1] contains 7,349 images of 37 breeds (12 cat, 25 dog) with pixel-level trimaps. We use the official *trainval* list (3,680 images), split 85/15 per breed into **{{n_train}} training** and **{{n_val}} validation** images, and the official *test* list (**{{n_test}} images**) as a held-out test set that is used only once. Trimap values are mapped to labels 0 = background, 1 = pet, 2 = border. The classes are imbalanced: in the training masks, background covers {{share_bg:.1f}}% of pixels, pet {{share_pet:.1f}}% and border only {{share_border:.1f}}%.

Images are resized to 256×256 with bilinear interpolation, and masks with nearest neighbour so that labels are never mixed. Images are normalised with the ImageNet mean and standard deviation. To make training fast on a single GPU, the resized images are stored once in a memory-mapped uint8 cache. **Augmentation** (training only) consists of a random resized crop (area 50–100%), a horizontal flip, a ±15° rotation with probability 0.3 and colour jitter (brightness, contrast, saturation 0.3, hue 0.03). With torchvision v2 transforms, the same geometric transform is applied to the image and the mask.

[[figs:dataset_examples.png,augmentation_examples.png|Figure 1. Left: training images and their 3-class masks (dark = background, blue = pet, yellow = border). Right: one image and its mask under five random augmentations.]]

## 4. Methodology and Architectures

### 4.1 Baseline: encoder–decoder CNN
The baseline is a plain fully convolutional encoder–decoder trained from scratch ({{baseline_ce_aug.params:.1f}} M parameters). The encoder has four stages of two 3×3 convolutions (each with BatchNorm and ReLU) followed by 2×2 max-pooling (32→64→128→256 channels), so a 256×256 input is reduced to 16×16. A 512-channel bottleneck follows. The decoder mirrors the encoder with four 2×2 transposed convolutions (stride 2), each followed by a 3×3 conv-BN-ReLU, and a final 1×1 convolution gives 3 class scores per pixel. The baseline has **no skip connections**, so all spatial detail has to pass through the 16×16 bottleneck.

### 4.2 Improved: U-Net with a ResNet-18 encoder
The improved model ({{unet_ce_aug.params:.1f}} M parameters) uses an **ImageNet-pretrained ResNet-18** as the encoder, taking feature maps at strides 2, 4, 8, 16 and 32 (64, 64, 128, 256 and 512 channels). Each of the five decoder blocks upsamples ×2 bilinearly, **concatenates the encoder feature map of the same resolution** (skip connection) and applies two 3×3 conv-BN-ReLU layers (256→128→64→64→32 channels), followed by a 1×1 classification layer.

### 4.3 Key differences
(1) *Skip connections* pass high-resolution edges directly to the decoder, which should help on thin structures and the border class. (2) *Residual blocks* make a deeper encoder easy to optimise. (3) *Transfer learning*: the ImageNet weights provide general visual features, which matters when only about 3k training images are available. To avoid destroying these features, the encoder is fine-tuned with a learning rate 10× lower than the decoder's.

### 4.4 Loss functions and training
**Cross-Entropy (CE)** averages the per-pixel log-loss, so frequent classes dominate it. The **soft Dice loss** [5] is 1 − mean_c (2Σp·g + ε)/(Σp + Σg + ε) over softmax probabilities *p* and one-hot targets *g*, with sums over the batch. It optimises region overlap directly, and every class has equal weight. The **combined loss** is CE + Dice. All runs use AdamW (lr 1e-3, encoder 1e-4, weight decay 1e-4), one warm-up epoch followed by cosine decay, 30 epochs, batch size 16, mixed precision and seed 42. The checkpoint with the highest **validation** mIoU is the one evaluated on the test set.

### 4.5 Metrics
From a confusion matrix accumulated over all test pixels we compute, per class, IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN), precision and recall, plus overall pixel accuracy. mIoU, mDice and so on are unweighted means over the three classes, so the small border class counts as much as the background.

## 5. Experiments

Six runs cover three ablations: **A1 Architecture**: baseline vs. U-Net/ResNet-18 (CE, with augmentation). **A2 Augmentation**: with vs. without augmentation, for *both* models, to see whether its effect depends on model capacity and pretraining. **A3 Loss function**: CE vs. Dice vs. CE + Dice on U-Net/ResNet-18 with augmentation. All other settings (data split, seed, input size, epochs, optimiser, schedule) are identical. Training was done on a Google Colab T4 GPU.

## 6. Results

[[table:main|Table 1. Test-set results of all runs (best value per column in bold). m* = mean over background, pet and border.]]

% REVIEW the sentences in this section after the final run
Pixel accuracy is high for all models because most pixels are background, so it hides differences between them. The mIoU and especially the border IoU separate the models much more clearly, which is why we use per-class IoU and Dice as the main metrics.

**A1: Architecture.** Replacing the baseline with U-Net/ResNet-18 changes test mIoU by **{{gain_arch.miou:+.3f}}** (pet IoU {{gain_arch.pet_iou:+.3f}}, border IoU {{gain_arch.border_iou:+.3f}}). The learning curves (Fig. 2) show the pretrained U-Net converging within a few epochs, while the baseline improves slowly. The baseline's best validation mIoU is reached at epoch {{baseline_ce_aug.epoch}} and the U-Net's at epoch {{unet_ce_aug.epoch}}.

[[table:A1_architecture|Table 2. Ablation A1: architecture (CE loss, with augmentation).]]

[[fig:curves_A1_architecture.png|0.66|Figure 2. Validation mIoU and training loss per epoch: baseline CNN vs. U-Net/ResNet-18.]]

**A2: Data augmentation.** Augmentation changes test mIoU by {{gain_aug_base.miou:+.3f}} for the baseline and by {{gain_aug_unet.miou:+.3f}} for the U-Net. Fig. 3 shows the gap between training and validation loss with and without augmentation.

[[table:A2_augmentation|Table 3. Ablation A2: with vs. without data augmentation (CE loss).]]

[[fig:augmentation_generalisation_gap.png|0.62|Figure 3. Training (solid) and validation (dashed) loss with augmentation (colour) and without (grey).]]

**A3: Loss function.** Compared with CE, the Dice loss changes test mIoU by {{gain_dice.miou:+.3f}} (border IoU {{gain_dice.border_iou:+.3f}}) and CE + Dice by {{gain_comb.miou:+.3f}} (border IoU {{gain_comb.border_iou:+.3f}}). The rare border class is where the loss functions differ most (Fig. 4, right).

[[table:A3_loss|Table 4. Ablation A3: loss functions on U-Net/ResNet-18 (with augmentation).]]

[[figs:bars_A3_loss.png,per_class_iou.png|Figure 4. Left: test metrics for the three loss functions. Right: per-class test IoU of all runs.]]

## 7. Qualitative Results, Failure Cases and Limitations

Figure 5 shows predictions on six randomly chosen (not hand-picked) test images. Figure 6 shows the six test images with the lowest pet IoU for {{best.name}}. Over the whole test set, the median per-image pet IoU is {{median_pet_iou:.3f}} and {{frac_below_05:.1f}}% of images score below 0.5.

[[fig:qualitative_predictions.png|0.7|Figure 5. Random test images: input, ground truth, and the predictions of the baseline and the best model (overlay: blue = pet, yellow = border).]]

[[fig:failure_cases.png|0.7|Figure 6. Failure cases: the six test images with the lowest pet IoU for the best model; red = misclassified pixels.]]

% REVIEW: describe what the failure figure actually shows
**Failure analysis.** Errors cluster in a few situations: (i) **small pets**: the mean pet IoU is {{small_pet_iou:.2f}} for the 10% of test images where the pet covers the smallest area, vs. {{large_pet_iou:.2f}} for the largest 10% (Fig. 7, left); (ii) **low contrast** between fur and background (e.g. dark animals in dark scenes); (iii) **occlusion and clutter**, such as people, cages or other objects touching the animal; (iv) **ambiguous labels**: the border band is by definition uncertain, and some trimaps are coarse. Mean pet IoU is {{cat_iou:.3f}} for cats and {{dog_iou:.3f}} for dogs. The hardest breeds are {{worst_breeds}}, and the easiest are {{best_breeds}} (Fig. 7, right).

[[figs:pet_size_vs_iou.png,per_breed_pet_iou.png|Figure 7. Left: per-image pet IoU vs. the fraction of the image covered by the pet. Right: mean pet IoU per breed (best model).]]

**Limitations.** (1) Each configuration was trained once (seed 42) because of the GPU budget, so differences of about ±0.005 mIoU may lie within run-to-run noise. (2) Square resizing to 256×256 distorts the aspect ratio and removes fine detail, which hurts the thin border class. (3) The border class follows the annotators' trimap convention, so part of the remaining border error comes from the labels. (4) Results are for one dataset of mostly centred, single animals; scenes with several animals or other animal species are not covered.

## 8. Contributions

% EDIT: adjust the split of work to what each member actually did
**Project contributions:** (1) a config-driven, seeded and resumable PyTorch pipeline with a one-click Colab notebook; (2) implementations of a scratch encoder–decoder baseline and a U-Net with a ResNet encoder; (3) Dice and CE + Dice losses and confusion-matrix metrics; (4) three controlled ablations with tables and learning curves; (5) a failure analysis by object size, breed and species.
**Team:** *Madhur Jain*: data pipeline (download, splits, cache, augmentation), U-Net/ResNet model, training loop, Colab runs, report. *Pallav Surana*: baseline CNN, loss functions and metrics, ablation design, figures and failure analysis, presentation. Both members analysed the results and wrote the conclusions.

## 9. Conclusion

% REVIEW after the final run
We built and evaluated two segmentation models on Oxford-IIIT Pet. The best model by validation mIoU, {{best.name}}, reaches a test mIoU of {{best.miou}} (pet IoU {{best.pet_iou}}). Changing the architecture from the baseline to the pretrained U-Net changes mIoU by {{gain_arch.miou:+.3f}}; the effects of augmentation ({{gain_aug_base.miou:+.3f}} on the baseline, {{gain_aug_unet.miou:+.3f}} on the U-Net) and of the loss function ({{gain_dice.miou:+.3f}} for Dice, {{gain_comb.miou:+.3f}} for CE + Dice, both relative to CE) are reported in Section 6. Remaining errors involve small or low-contrast pets and the ambiguous border band. Future work: higher input resolution, several seeds per configuration, boundary-aware losses, and stronger encoders (e.g. ResNet-50, or vision transformers / SAM-style foundation models).

## References

[1] O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* IEEE CVPR, 2012.

[2] O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.

[3] K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* IEEE CVPR, 2016.

[4] J. Long, E. Shelhamer, T. Darrell. *Fully Convolutional Networks for Semantic Segmentation.* IEEE CVPR, 2015.

[5] F. Milletari, N. Navab, S.-A. Ahmadi. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* 3DV, 2016.

[6] A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS, 2019.
