# Viva questions and answers

Numbers in double braces are filled from `results/` when the slides are built
(`python scripts/make_slides.py`). The rendered appendix slides show the actual values.

### Q1. What is the difference between image classification, semantic segmentation and instance segmentation?
Classification gives one label per image. Semantic segmentation gives a class to every pixel but does not separate two objects of the same class. Instance segmentation also separates individual objects (pet #1 vs. pet #2). Our task is semantic segmentation with 3 classes.

### Q2. Why three classes? What is the "border" class?
The dataset's trimaps mark pet, background and an uncertain band around the outline. We keep that band as its own class (border) instead of ignoring it. It is thin and rare ({{share_border:.1f}}% of training pixels), so it is the hardest class and the one that shows best how well a model localises edges.

### Q3. How did you split the data, and why is the test set never used for tuning?
The official trainval list is split 85/15 per breed into {{n_train}} train and {{n_val}} validation images; the official test list ({{n_test}} images) is evaluated only once with the checkpoint chosen on validation mIoU. Selecting models or hyper-parameters on the test set would overestimate how well the model generalises.

### Q4. Why does the baseline produce blurrier boundaries than U-Net?
The baseline compresses the image to 16×16 and has no skip connections, so fine spatial detail lost by pooling cannot be recovered by the decoder. U-Net concatenates high-resolution encoder features into the decoder at each scale, so edges and thin parts (ears, legs, tails) survive.

### Q5. What do residual connections do, and why use a ResNet encoder?
A residual block learns F(x) and outputs F(x) + x. The identity path lets gradients flow directly, so deep networks train well. A ResNet-18 pretrained on ImageNet already detects edges, textures and object parts, which is valuable when only about 3k labelled images are available.

### Q6. Why a lower learning rate for the pretrained encoder?
The encoder starts from good weights and the decoder from random ones. A 10× smaller encoder learning rate (1e-4 vs. 1e-3) lets the decoder learn quickly without large early gradients destroying the pretrained features.

### Q7. Define IoU and Dice. How are they related?
IoU = |A∩B| / |A∪B| = TP/(TP+FP+FN). Dice = 2|A∩B| / (|A|+|B|) = 2TP/(2TP+FP+FN), which is the F1 score. They are monotonically related: Dice = 2·IoU/(1+IoU), so Dice is always ≥ IoU and both rank models the same way for a single class.

### Q8. Why is pixel accuracy not enough?
Background is about {{share_bg:.0f}}% of pixels, so a model that predicts background more often still gets high accuracy while missing the pet's outline. mIoU averages over classes, so the small border class counts as much as the background. That is why mIoU separates the models much more clearly than pixel accuracy.

### Q9. How do you compute the metrics: per image or over the dataset?
We accumulate one confusion matrix over all test pixels and compute IoU, Dice, precision and recall per class from it (dataset-level), then average over the 3 classes. Per-image pet IoU is computed separately and used only for the failure analysis.

### Q10. What is the Dice loss and why might it help?
Soft Dice loss = 1 − mean over classes of (2Σp·g + ε)/(Σp + Σg + ε), using softmax probabilities, so it is differentiable. It directly optimises overlap and gives each class equal weight regardless of its size, which helps rare classes such as the border. Cross-entropy gives smoother gradients early in training, which is why CE + Dice is a common combination.

### Q11. What did the loss-function ablation show?
Relative to CE, Dice changed test mIoU by {{gain_dice.miou:+.3f}} and CE + Dice by {{gain_comb.miou:+.3f}}. Border IoU changed by {{gain_dice.border_iou:+.3f}} and {{gain_comb.border_iou:+.3f}} respectively, and mean recall went up, while CE kept a slightly higher pet IoU. All three are within 0.004 mIoU, which is within the noise of single-seed runs, so we do not claim one loss is clearly better.

### Q12. What did augmentation change, and why might the effect differ between the two models?
Augmentation changed mIoU by {{gain_aug_base.miou:+.3f}} for the baseline and by {{gain_aug_unet.miou:+.3f}} for the U-Net. A scratch model has to learn invariances from the data alone, while a pretrained encoder has already learned many of them from ImageNet. That matches what we saw: the baseline gained more. Without augmentation, both models overfit: training loss fell to 0.06–0.08 while validation loss rose after about epoch 10.

### Q13. How do you make sure the mask stays aligned with the augmented image?
We use torchvision v2 transforms with the image wrapped as `tv_tensors.Image` and the mask as `tv_tensors.Mask`. The same random crop, flip and rotation are applied to both, masks are resampled with nearest neighbour (no invalid in-between labels), and colour jitter is applied only to the image.

### Q14. What are the main failure cases of your best model?
Surprisingly, most of the six worst cases are annotation errors: 7 test trimaps contain no pet pixels at all (we checked the raw files), so a correct prediction scores IoU 0. Genuine failures are small pets (mean IoU {{small_pet_iou:.2f}} for the smallest 10% vs. {{large_pet_iou:.2f}} for the largest 10%), thin parts such as legs and tails, and the ambiguous border band. The hardest breeds were {{worst_breeds}}.

### Q15. How did you make the results reproducible?
A fixed seed (42) controls the split, initialisation, data order and augmentation; the split lists are saved; every run writes its exact config, per-epoch history and best checkpoint; one command (`scripts/run_all.py`) regenerates all metrics, tables and figures; and the report and slides are generated from those files, so no number is typed by hand.

### Q16. Why train on 256×256 and not the original resolution?
For compute: 30 epochs × 6 runs had to fit on a free Colab T4. 256 px keeps the pets clearly visible while allowing batch size 16 with mixed precision. The cost is lost fine detail and aspect-ratio distortion, which mainly hurts the thin border class.

### Q17. What is mixed-precision training and does it change the results?
Forward and backward passes run in float16 on the GPU, with a gradient scaler to avoid underflow, while weights and the loss stay in float32. It roughly doubles speed and halves memory on a T4. Accuracy is generally unaffected, and we compute the loss in float32 for stability.

### Q18. What would you do with more time or compute?
Train several seeds per configuration to get confidence intervals; use higher resolution or the original aspect ratio; try boundary-aware losses (e.g. Lovász or boundary loss), stronger encoders (ResNet-50, ConvNeXt), test-time augmentation, and compare with foundation models such as SAM.

### Q19. Your baseline has fewer parameters. Is the comparison fair?
Not purely in terms of size: the U-Net has {{unet_ce_aug.params:.1f}} M parameters vs. {{baseline_ce_aug.params:.1f}} M, and it is pretrained. A1 measures the whole design (skip connections + residual pretrained encoder), which is the practical question. Separating the effects would need further runs, e.g. a U-Net trained from scratch or a baseline with skip connections; the code supports `pretrained: false` for this.

### Q20. What is the role of the validation set during training?
After every epoch we compute the validation loss and mIoU. The epoch with the best validation mIoU is saved as `best.pt` (model selection, a form of early stopping), and the learning curves show over- or under-fitting.
