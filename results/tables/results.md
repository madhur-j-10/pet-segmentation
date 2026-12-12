# Test-set results (all experiments)

Metrics are computed over all test pixels; m* = mean over the 3 classes (background, pet, border).

| model | mIoU | mDice | PixelAcc | Precision | Recall | IoU_pet | IoU_bg | IoU_border | best_val_mIoU | best_epoch | params_M | img_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN (CE, aug) | 0.7530 | 0.8484 | 0.9068 | 0.8592 | 0.8395 | 0.8285 | 0.9053 | 0.5253 | 0.7471 | 30 | 6.1964 | 225.5683 |
| Baseline CNN (CE, no aug) | 0.7294 | 0.8312 | 0.8938 | 0.8357 | 0.8270 | 0.8035 | 0.8936 | 0.4912 | 0.7260 | 23 | 6.1964 | 224.6716 |
| U-Net/ResNet18 (CE, aug) | 0.8167 | 0.8919 | 0.9374 | 0.8999 | 0.8850 | 0.8908 | 0.9419 | 0.6175 | 0.8115 | 28 | 14.4136 | 232.2940 |
| U-Net/ResNet18 (CE, no aug) | 0.8023 | 0.8822 | 0.9309 | 0.8894 | 0.8759 | 0.8774 | 0.9357 | 0.5939 | 0.8036 | 10 | 14.4136 | 206.1885 |
| U-Net/ResNet18 (Dice, aug) | 0.8201 | 0.8947 | 0.9370 | 0.8942 | 0.8951 | 0.8876 | 0.9422 | 0.6304 | 0.8115 | 28 | 14.4136 | 210.5202 |
| U-Net/ResNet18 (CE+Dice, aug) | 0.8185 | 0.8933 | 0.9373 | 0.8972 | 0.8897 | 0.8897 | 0.9420 | 0.6237 | 0.8122 | 28 | 14.4136 | 228.3463 |


## A1_architecture: Baseline CNN vs. U-Net/ResNet-18 (CE loss, with augmentation)

| model | mIoU | mDice | PixelAcc | Precision | Recall | IoU_pet | IoU_border | Δ mIoU vs first |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN (CE, aug) | 0.7530 | 0.8484 | 0.9068 | 0.8592 | 0.8395 | 0.8285 | 0.5253 | 0.0000 |
| U-Net/ResNet18 (CE, aug) | 0.8167 | 0.8919 | 0.9374 | 0.8999 | 0.8850 | 0.8908 | 0.6175 | 0.0637 |


## A2_augmentation: With vs. without data augmentation (CE loss, both models)

| model | mIoU | mDice | PixelAcc | Precision | Recall | IoU_pet | IoU_border | Δ mIoU vs first |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN (CE, no aug) | 0.7294 | 0.8312 | 0.8938 | 0.8357 | 0.8270 | 0.8035 | 0.4912 | 0.0000 |
| Baseline CNN (CE, aug) | 0.7530 | 0.8484 | 0.9068 | 0.8592 | 0.8395 | 0.8285 | 0.5253 | 0.0236 |
| U-Net/ResNet18 (CE, no aug) | 0.8023 | 0.8822 | 0.9309 | 0.8894 | 0.8759 | 0.8774 | 0.5939 | 0.0729 |
| U-Net/ResNet18 (CE, aug) | 0.8167 | 0.8919 | 0.9374 | 0.8999 | 0.8850 | 0.8908 | 0.6175 | 0.0873 |


## A3_loss: Loss functions on U-Net/ResNet-18 (with augmentation)

| model | mIoU | mDice | PixelAcc | Precision | Recall | IoU_pet | IoU_border | Δ mIoU vs first |
|---|---|---|---|---|---|---|---|---|
| U-Net/ResNet18 (CE, aug) | 0.8167 | 0.8919 | 0.9374 | 0.8999 | 0.8850 | 0.8908 | 0.6175 | 0.0000 |
| U-Net/ResNet18 (Dice, aug) | 0.8201 | 0.8947 | 0.9370 | 0.8942 | 0.8951 | 0.8876 | 0.6304 | 0.0034 |
| U-Net/ResNet18 (CE+Dice, aug) | 0.8185 | 0.8933 | 0.9373 | 0.8972 | 0.8897 | 0.8897 | 0.6237 | 0.0017 |

