# Pet Image Segmentation with Deep Learning

Semantic segmentation of cats and dogs on the **Oxford-IIIT Pet** dataset with PyTorch.
We compare a plain encoder–decoder **baseline CNN** with a **U-Net that uses an
ImageNet-pretrained ResNet-18 encoder**. Three ablation studies cover the
architecture, data augmentation, and the loss function (Cross-Entropy, Dice, CE + Dice).

**Group:** Madhur Jain (24ucs116), Pallav Surana (24ucc187)

<!-- RESULTS:START -->
**Test-set results** (3,669 official test images, 256×256, single run each, seed 42; best value per column in bold):

| Model | mIoU | mDice | Pixel acc. | Precision | Recall | IoU pet | IoU border |
|---|---|---|---|---|---|---|---|
| Baseline CNN (CE, aug) | 0.753 | 0.848 | 0.907 | 0.859 | 0.840 | 0.829 | 0.525 |
| Baseline CNN (CE, no aug) | 0.729 | 0.831 | 0.894 | 0.836 | 0.827 | 0.803 | 0.491 |
| U-Net/ResNet18 (CE, aug) | 0.817 | 0.892 | **0.937** | **0.900** | 0.885 | **0.891** | 0.617 |
| U-Net/ResNet18 (CE, no aug) | 0.802 | 0.882 | 0.931 | 0.889 | 0.876 | 0.877 | 0.594 |
| U-Net/ResNet18 (Dice, aug) | **0.820** | **0.895** | 0.937 | 0.894 | **0.895** | 0.888 | **0.630** |
| U-Net/ResNet18 (CE+Dice, aug) | 0.818 | 0.893 | 0.937 | 0.897 | 0.890 | 0.890 | 0.624 |

Full tables: [`results/tables/results.md`](results/tables/results.md) · figures: [`results/figures/`](results/figures/) · report: [`report/Pet_Segmentation_Report.pdf`](report/Pet_Segmentation_Report.pdf)

![Predictions](results/figures/qualitative_predictions.png)
<!-- RESULTS:END -->

---

## 1. Task

Every pixel is assigned one of three classes, taken from the dataset's trimaps:

| label | class | meaning |
|---|---|---|
| 0 | background | everything that is not the animal |
| 1 | pet | the animal's body |
| 2 | border | the thin uncertain band around the pet's outline |

Metrics are computed over all test pixels: **IoU, Dice, pixel accuracy, precision, recall**.
We report the per-class values and their mean over the 3 classes (mIoU, mDice, …).

## 2. Repository layout

```
pet-segmentation/
├── configs/
│   ├── default.yaml       # settings for the reported results (GPU / Colab)
│   ├── cpu_small.yaml     # reduced setting for CPU-only machines
│   └── smoke.yaml         # 2-minute end-to-end pipeline check
├── src/
│   ├── data.py            # download (+mirror, MD5 check), splits, cache, augmentation
│   ├── models.py          # BaselineCNN, UNetResNet
│   ├── losses.py          # Dice loss, CE + Dice loss
│   ├── metrics.py         # confusion-matrix metrics (IoU, Dice, acc., P, R)
│   ├── engine.py          # training loop (AMP, resume, best-checkpoint), evaluation
│   └── utils.py           # config inheritance, seeding, I/O
├── scripts/
│   ├── run_all.py         # train + evaluate all experiments, then make figures
│   ├── train.py           # train a single experiment
│   ├── evaluate.py        # re-evaluate checkpoints on the test set
│   ├── make_figures.py    # tables + figures from results/
│   ├── make_report.py     # builds report/Pet_Segmentation_Report.pdf from results/
│   ├── make_slides.py     # builds slides/Pet_Segmentation_Presentation.pptx
│   └── build_notebook.py  # regenerates notebooks/colab_run.ipynb
├── notebooks/colab_run.ipynb   # one-click Colab runner
├── results/               # metrics JSON, per-epoch histories, tables, figures
├── report/                # project report (PDF) + its source text
├── slides/                # presentation (PPTX, with speaker notes)
└── docs/viva_questions.md # 15+ viva questions with answers
```

## 3. Reproducing the results

### Google Colab (recommended)
1. Open `notebooks/colab_run.ipynb` in Colab and select a **T4 GPU** runtime.
2. Set `REPO_URL` to this repository (or upload the repo as `pet-segmentation.zip`).
3. Run all cells. The dataset downloads automatically, all 6 experiments train
   (about 1–1.5 h), and the tables and figures appear in `results/`. Results are kept on
   Google Drive. After a disconnect, re-running the notebook resumes where it stopped.

### Local
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py --config configs/smoke.yaml     # pipeline check (CPU, ~2 min)
python scripts/run_all.py --config configs/default.yaml   # full study (GPU recommended)
python scripts/run_all.py --config configs/cpu_small.yaml # no GPU: 128 px, 12 epochs
```
Single experiment: `python scripts/train.py --config configs/default.yaml --exp unet_dice_aug`.

Report and slides (they read only `results/`):
```bash
python scripts/make_report.py && python scripts/make_slides.py
```

### Determinism
The seed (42) fixes the train/val split, the weight initialisation, the data order and
the augmentations. The split lists are saved in `results/splits/`. cuDNN autotuning is
left on for speed, so GPU runs can differ in the last decimal places. Set
`deterministic: true` in the config for bit-exact runs (slower).

## 4. Data and preprocessing

* **Source:** Oxford-IIIT Pet, with 37 breeds (12 cat, 25 dog) and 7,349 images with pixel trimaps.
  It is downloaded from the official host, with a byte-identical Hugging Face mirror as a fallback.
  Both archives are checked against the official MD5 sums.
* **Splits:** the official `trainval` list (3,680 images) is split 85/15 into
  **train (3,129) / validation (551)**, stratified by breed. The official `test` list
  (**3,669 images**) is used only once, for the final evaluation.
* **Preprocessing:** images are resized to 256×256 (bilinear) and masks with nearest
  neighbour, then normalised with ImageNet mean/std. A uint8 memory-mapped cache
  avoids decoding JPEGs every epoch.
* **Augmentation (train only):** random resized crop (scale 0.5–1), horizontal flip,
  rotation ±15° (p = 0.3), colour jitter. Geometric transforms move the image and the mask together.

## 5. Models

| | Baseline CNN | U-Net / ResNet-18 |
|---|---|---|
| Encoder | 4 × (2 conv3×3-BN-ReLU + max-pool), 32→256 ch, from scratch | ResNet-18 (ImageNet-pretrained), residual blocks |
| Bottleneck | 512 ch at 1/16 resolution | 512 ch at 1/32 resolution |
| Decoder | 4 × transposed conv ×2 + conv | 5 × (bilinear ×2, concat skip, 2 conv) |
| Skip connections | **none** | **yes**, at 1/2, 1/4, 1/8, 1/16 |
| Parameters | 6.2 M | 14.4 M |

## 6. Experiments

| run | model | loss | augmentation | used in ablation |
|---|---|---|---|---|
| `baseline_ce_aug` | Baseline CNN | CE | ✓ | A1, A2 |
| `baseline_ce_noaug` | Baseline CNN | CE | ✗ | A2 |
| `unet_ce_aug` | U-Net/ResNet-18 | CE | ✓ | A1, A2, A3 |
| `unet_ce_noaug` | U-Net/ResNet-18 | CE | ✗ | A2 |
| `unet_dice_aug` | U-Net/ResNet-18 | Dice | ✓ | A3 |
| `unet_combined_aug` | U-Net/ResNet-18 | CE + Dice | ✓ | A3 |

All runs share the same split, seed, 256 px input, 30 epochs, batch size 16, AdamW
(lr 1e-3, encoder lr 1e-4, weight decay 1e-4), 1 warm-up epoch plus cosine decay, and mixed
precision. The checkpoint with the best **validation** mIoU is the one evaluated on test.

## 7. Limitations

Single seed per configuration (GPU budget); square resizing distorts aspect ratio; the
border class is defined by annotators' trimaps and is inherently ambiguous; results are
for 256 px inputs.

## References
1. O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* CVPR 2012.
2. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
3. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
4. J. Long, E. Shelhamer, T. Darrell. *Fully Convolutional Networks for Semantic Segmentation.* CVPR 2015.
5. F. Milletari, N. Navab, S.-A. Ahmadi. *V-Net (Dice loss).* 3DV 2016.
