"""Build every table and figure from the results folder.

    python scripts/make_figures.py --config configs/default.yaml
    python scripts/make_figures.py --config configs/default.yaml --no-models   # tables/curves only

Tables and metric charts need only results/ (JSON + CSV). The qualitative
figures (predictions, failure cases, dataset/augmentation examples) also need
the dataset and the best.pt checkpoints; they are skipped if those are missing.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from _common import setup

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# ---- visual system (validated categorical palette, recessive axes) -------- #
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MASK_COLORS = ["#2b2b2b", "#257de0", "#f2a600"]          # background, pet, border
MASK_CMAP = ListedColormap(MASK_COLORS)
METRICS = [("miou", "mIoU"), ("mdice", "mDice"), ("pixel_acc", "Pixel acc."),
           ("mprecision", "Precision"), ("mrecall", "Recall")]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_results(cfg: dict):
    from src.utils import load_json, results_paths
    paths = results_paths(cfg)
    res, hist = {}, {}
    for name in cfg["experiments"]:
        f = paths["metrics"] / f"{name}_test.json"
        if f.exists():
            res[name] = load_json(f)
        h = paths["runs"] / name / "history.csv"
        if h.exists():
            hist[name] = pd.read_csv(h)
    return paths, res, hist


# Hue encodes model + loss (validated: at most 3 hues + a dark neutral appear together);
# "no augmentation" is a secondary encoding on the same hue (hatched bars, dotted lines).
HUE = {("baseline_cnn", "ce"): "#f47230", ("unet_resnet", "ce"): "#257de0",
       ("unet_resnet", "dice"): "#00b894", ("unet_resnet", "combined"): "#4a4a4a"}


def _exp_settings(cfg, name):
    from src.utils import experiment_config
    e = experiment_config(cfg, name)
    return e["model"]["name"], e["loss"]["name"], e["augmentation"]["enabled"]


def color_of(cfg, name):
    """Colour follows the experiment's model/loss, never its rank."""
    model, loss, _ = _exp_settings(cfg, name)
    return HUE.get((model, loss), "#6a4ce2")


def is_aug(cfg, name):
    return _exp_settings(cfg, name)[2]


def line_style(cfg, name):
    return "-" if is_aug(cfg, name) else ":"


def bar_style(cfg, name):
    c = color_of(cfg, name)
    if is_aug(cfg, name):
        return dict(color=c)
    return dict(facecolor=matplotlib.colors.to_rgba(c, 0.35), edgecolor=c, hatch="////", linewidth=1)


def label_of(cfg, name):
    return cfg.get("display_names", {}).get(name, name)


def best_experiment(res: dict) -> str:
    """Model selection on the *validation* set (best_val_miou), not on test."""
    return max(res, key=lambda n: res[n]["best_val_miou"])


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def results_table(cfg, res) -> pd.DataFrame:
    rows = []
    for name, r in res.items():
        t = r["test"]
        rows.append({
            "experiment": name, "model": label_of(cfg, name),
            "mIoU": t["miou"], "mDice": t["mdice"], "PixelAcc": t["pixel_acc"],
            "Precision": t["mprecision"], "Recall": t["mrecall"],
            "IoU_pet": t["per_class"]["pet"]["iou"], "IoU_bg": t["per_class"]["background"]["iou"],
            "IoU_border": t["per_class"]["border"]["iou"],
            "best_val_mIoU": r["best_val_miou"], "best_epoch": r["best_epoch"],
            "params_M": r["params_m"], "img_per_s": r["inference_img_per_s"],
        })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, floatfmt=".4f") -> str:
    cols = list(df.columns)
    fmt = lambda v: (f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_tables(cfg, res, paths):
    df = results_table(cfg, res)
    df.to_csv(paths["tables"] / "all_results.csv", index=False, float_format="%.5f")
    md = ["# Test-set results (all experiments)\n",
          "Metrics are computed over all test pixels; m* = mean over the 3 classes "
          "(background, pet, border).\n", to_markdown(df.drop(columns=["experiment"])), ""]
    for key, ab in cfg.get("ablations", {}).items():
        runs = [r for r in ab["runs"] if r in res]
        if len(runs) < 2:
            continue
        sub = df.set_index("experiment").loc[runs,
              ["model", "mIoU", "mDice", "PixelAcc", "Precision", "Recall", "IoU_pet", "IoU_border"]].reset_index(drop=True)
        ref = sub.iloc[0]
        sub["Δ mIoU vs first"] = sub["mIoU"] - ref["mIoU"]
        sub.to_csv(paths["tables"] / f"{key}.csv", index=False, float_format="%.5f")
        md += [f"## {key}: {ab['title']}\n", to_markdown(sub), ""]
    (paths["tables"] / "results.md").write_text("\n".join(md))
    return df


# --------------------------------------------------------------------------- #
# Metric figures (need only results/)
# --------------------------------------------------------------------------- #
def fig_training_curves(cfg, hist, paths):
    for name, h in hist.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        c = color_of(cfg, name)
        axes[0].plot(h.epoch, h.train_loss, color=c, label="train")
        axes[0].plot(h.epoch, h.val_loss, color=c, ls="--", label="validation")
        axes[0].set(title="Loss", xlabel="epoch", ylabel="loss")
        axes[0].legend()
        axes[1].plot(h.epoch, h.val_miou, color=c, label="val mIoU")
        axes[1].plot(h.epoch, h.val_pet_iou, color=c, ls=":", label="val pet IoU")
        b = h.val_miou.idxmax()
        axes[1].scatter([h.epoch[b]], [h.val_miou[b]], s=40, color=c, edgecolor="white", zorder=3)
        axes[1].annotate(f"best {h.val_miou[b]:.3f} (ep {int(h.epoch[b])})", (h.epoch[b], h.val_miou[b]),
                         textcoords="offset points", xytext=(-10, -16), ha="right", fontsize=9, color=TEXT2)
        axes[1].set(title="Validation IoU", xlabel="epoch", ylabel="IoU")
        axes[1].legend(loc="lower right")
        for ax in axes:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.suptitle(label_of(cfg, name), fontweight="bold")
        fig.savefig(paths["figures"] / f"curves_{name}.png")
        plt.close(fig)


def fig_compare_curves(cfg, hist, paths, names=None, fname="curves_all_val_miou.png", title=None):
    names = [n for n in (names or hist) if n in hist]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in names:
        h = hist[n]
        axes[0].plot(h.epoch, h.val_miou, color=color_of(cfg, n), ls=line_style(cfg, n), label=label_of(cfg, n))
        axes[1].plot(h.epoch, h.train_loss, color=color_of(cfg, n), ls=line_style(cfg, n), label=label_of(cfg, n))
    axes[0].set(title="Validation mIoU", xlabel="epoch", ylabel="mIoU")
    axes[1].set(title="Training loss (scale differs per loss function)", xlabel="epoch", ylabel="loss")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(3, len(names)), fontsize=8.5, bbox_to_anchor=(0.5, -0.17 if len(names) > 3 else -0.11))
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.savefig(paths["figures"] / fname)
    plt.close(fig)


def fig_aug_overfitting(cfg, hist, paths):
    """Train vs. val loss with and without augmentation: the generalisation gap."""
    pairs = [("baseline_ce_noaug", "baseline_ce_aug"), ("unet_ce_noaug", "unet_ce_aug")]
    pairs = [p for p in pairs if all(n in hist for n in p)]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.6), squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        for n in pair:
            c = color_of(cfg, n) if is_aug(cfg, n) else "#8c8c8c"      # grey = without augmentation
            tag = "with aug" if is_aug(cfg, n) else "no aug"
            ax.plot(hist[n].epoch, hist[n].train_loss, color=c, label=f"{tag}: train")
            ax.plot(hist[n].epoch, hist[n].val_loss, color=c, ls="--", label=f"{tag}: validation")
        model = "Baseline CNN" if pair[0].startswith("baseline") else "U-Net/ResNet-18"
        ax.set(title=f"{model}: train (solid) vs. validation (dashed)", xlabel="epoch", ylabel="CE loss")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8)
    fig.savefig(paths["figures"] / "augmentation_generalisation_gap.png")
    plt.close(fig)


def fig_metric_bars(cfg, res, paths, names, fname, title):
    names = [n for n in names if n in res]
    if not names:
        return
    x = np.arange(len(METRICS))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(METRICS) + 0.9 * len(names)), 3.8))
    for i, n in enumerate(names):
        vals = [res[n]["test"][k] for k, _ in METRICS]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92,
                      label=label_of(cfg, n), **bar_style(cfg, n))
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, color=TEXT2, rotation=90 if len(names) > 3 else 0)
    ax.set_xticks(x, [l for _, l in METRICS])
    lo = min(res[n]["test"][k] for n in names for k, _ in METRICS)
    ax.set_ylim(max(0, lo - 0.1), 1.0 + 0.04 * len(names))
    ax.set(ylabel="test score", title=title)
    ax.legend(fontsize=8, ncol=min(3, len(names)), loc="upper left")
    fig.savefig(paths["figures"] / fname)
    plt.close(fig)


def fig_per_class(cfg, res, paths):
    from src.data import CLASS_NAMES
    names = list(res)
    x = np.arange(len(CLASS_NAMES))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, n in enumerate(names):
        vals = [res[n]["test"]["per_class"][c]["iou"] for c in CLASS_NAMES]
        ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92, label=label_of(cfg, n), **bar_style(cfg, n))
    ax.set_xticks(x, CLASS_NAMES)
    ax.set(ylabel="test IoU", title="Per-class test IoU", ylim=(0, 1.05))
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.savefig(paths["figures"] / "per_class_iou.png")
    plt.close(fig)


def fig_confusion(cfg, res, paths, names):
    from src.data import CLASS_NAMES
    names = [n for n in names if n in res]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), squeeze=False)
    for ax, n in zip(axes[0], names):
        cm = np.array(res[n]["test"]["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.6 else TEXT, fontsize=10)
        ax.set_xticks(range(3), CLASS_NAMES); ax.set_yticks(range(3), CLASS_NAMES)
        ax.set(xlabel="predicted", ylabel="true", title=label_of(cfg, n)); ax.grid(False)
    fig.suptitle("Row-normalised confusion matrices (test)", fontweight="bold")
    fig.savefig(paths["figures"] / "confusion_matrices.png")
    plt.close(fig)


def fig_per_breed(cfg, paths, name):
    f = paths["metrics"] / f"{name}_per_image.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    g = df.groupby(["breed", "species"]).pet_iou.mean().reset_index().sort_values("pet_iou")
    fig, ax = plt.subplots(figsize=(7, 0.15 * len(g) + 1.0))
    cols = [SERIES[1] if s == "cat" else SERIES[0] for s in g.species]
    ax.barh(g.breed, g.pet_iou, color=cols, height=0.7)
    ax.set_xlim(max(0, g.pet_iou.min() - 0.1), 1.0)
    ax.set(xlabel="mean per-image pet IoU (test)", title=f"Per-breed performance: {label_of(cfg, name)}")
    ax.legend(handles=[Patch(color=SERIES[1], label="cat"), Patch(color=SERIES[0], label="dog")], loc="lower right")
    ax.tick_params(axis="y", labelsize=7); ax.grid(axis="y", visible=False)
    fig.savefig(paths["figures"] / "per_breed_pet_iou.png")
    plt.close(fig)
    sp = df.groupby("species").pet_iou.agg(["mean", "std", "count"]).reset_index()
    sp.to_csv(paths["tables"] / "per_species_best_model.csv", index=False, float_format="%.5f")
    g.to_csv(paths["tables"] / "per_breed_best_model.csv", index=False, float_format="%.5f")


def fig_size_vs_iou(cfg, paths, name):
    f = paths["metrics"] / f"{name}_per_image.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for sp, c in (("dog", SERIES[0]), ("cat", SERIES[1])):
        d = df[df.species == sp]
        ax.scatter(d.pet_fraction, d.pet_iou, s=10, alpha=0.45, color=c, label=sp, edgecolors="none")
    # binned mean, to show the trend
    bins = np.linspace(0, df.pet_fraction.max() + 1e-6, 11)
    mid, mean = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        d = df[(df.pet_fraction >= lo) & (df.pet_fraction < hi)]
        if len(d) >= 10:
            mid.append((lo + hi) / 2); mean.append(d.pet_iou.mean())
    ax.plot(mid, mean, color=TEXT, lw=2, label="binned mean")
    ax.set(xlabel="fraction of image covered by the pet (ground truth)", ylabel="per-image pet IoU",
           title="Per-image pet IoU vs. pet size (test)")
    ax.legend(loc="lower right")
    fig.savefig(paths["figures"] / "pet_size_vs_iou.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Qualitative figures (need dataset + checkpoints)
# --------------------------------------------------------------------------- #
def predict(model, img_u8: np.ndarray, device) -> np.ndarray:
    import torch
    from src.data import IMAGENET_MEAN, IMAGENET_STD
    x = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255.0
    x = (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1)
    with torch.no_grad():
        return model(x[None].to(device)).argmax(1)[0].cpu().numpy()


def overlay(img, mask, alpha=0.45):
    col = np.array([matplotlib.colors.to_rgb(c) for c in MASK_COLORS])
    out = img / 255.0
    sel = mask > 0
    out[sel] = (1 - alpha) * out[sel] + alpha * col[mask[sel]]
    return out


def mask_legend(fig):
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(MASK_COLORS, ["background", "pet", "border"])],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))


def _grid(n_rows, n_cols):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.75 * n_cols + 0.6, 1.8 * n_rows + 0.5), squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    return fig, axes


def fig_predictions(cfg, data, paths, res, names, n=6):
    """Fixed random test images (one per column): image / ground truth / each model's prediction."""
    import torch
    from src.engine import load_trained
    from src.utils import experiment_config, get_device
    device = get_device(cfg.get("device", "auto"))
    models = {nm: load_trained(experiment_config(cfg, nm), device)[0] for nm in names}
    idx = np.random.default_rng(cfg["seed"]).choice(len(data.samples("test")), n, replace=False)
    rows = ["Image", "Ground truth"] + [label_of(cfg, nm).replace(" (", "\n(") for nm in names]
    fig, axes = _grid(len(rows), n)
    for c, j in enumerate(idx):
        img, gt = data.raw("test", int(j))
        s = data.sample_for("test", int(j))
        axes[0, c].imshow(img); axes[0, c].set_title(f"{s.breed.replace('_', ' ')}\n({s.species_name})", fontsize=8)
        axes[1, c].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=2)
        for r, nm in enumerate(names, start=2):
            p = predict(models[nm], img, device)
            inter = ((p == 1) & (gt == 1)).sum(); union = ((p == 1) | (gt == 1)).sum()
            axes[r, c].imshow(overlay(img, p))
            axes[r, c].set_xlabel(f"pet IoU {inter / max(union, 1):.2f}", fontsize=8, labelpad=2)
    for r, t in enumerate(rows):
        axes[r, 0].set_ylabel(t, fontsize=8.5, fontweight="bold")
    mask_legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
    fig.savefig(paths["figures"] / "qualitative_predictions.png")
    plt.close(fig)
    del models
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def fig_failures(cfg, data, paths, name, n=6):
    """The n test images with the lowest pet IoU for the selected model (one per column)."""
    from src.engine import load_trained
    from src.utils import experiment_config, get_device
    df = pd.read_csv(paths["metrics"] / f"{name}_per_image.csv").sort_values("pet_iou")
    device = get_device(cfg.get("device", "auto"))
    model = load_trained(experiment_config(cfg, name), device)[0]
    worst = df.head(n)
    fig, axes = _grid(4, n)
    for c, row in enumerate(worst.itertuples()):
        img, gt = data.raw("test", int(row.index))
        p = predict(model, img, device)
        err = (p != gt)
        axes[0, c].imshow(img); axes[0, c].set_title(f"{row.breed.replace('_', ' ')}\n({row.species})", fontsize=8)
        axes[1, c].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=2)
        axes[2, c].imshow(p, cmap=MASK_CMAP, vmin=0, vmax=2)
        axes[2, c].set_xlabel(f"pet IoU {row.pet_iou:.2f}", fontsize=8, labelpad=2)
        axes[3, c].imshow(err, cmap=ListedColormap(["#f5f5f5", "#ec4647"]), vmin=0, vmax=1)
        axes[3, c].set_xlabel(f"{err.mean() * 100:.0f}% pixels wrong", fontsize=8, labelpad=2)
    for r, t in enumerate(["Image", "Ground truth", "Prediction", "Errors (red)"]):
        axes[r, 0].set_ylabel(t, fontsize=8.5, fontweight="bold")
    mask_legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
    fig.savefig(paths["figures"] / "failure_cases.png")
    plt.close(fig)
    worst.to_csv(paths["tables"] / "failure_cases.csv", index=False)


def fig_dataset(cfg, data, paths, n=5):
    """Dataset examples (image + trimap-derived mask) and the class pixel distribution."""
    rng = np.random.default_rng(cfg["seed"] + 1)
    idx = rng.choice(len(data.samples("train")), n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8))
    for c, j in enumerate(idx):
        img, m = data.raw("train", int(data.index["train"][j]))
        s = data.samples("train")[j]
        axes[0, c].imshow(img); axes[0, c].set_title(f"{s.breed} ({s.species_name})", fontsize=8)
        axes[1, c].imshow(m, cmap=MASK_CMAP, vmin=0, vmax=2)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    mask_legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(paths["figures"] / "dataset_examples.png")
    plt.close(fig)

    # pixel share of each class in the training masks (shows class imbalance)
    m = np.asarray(data.tv_masks[data.index["train"]])
    share = np.bincount(m.ravel(), minlength=3) / m.size
    fig, ax = plt.subplots(figsize=(5, 2.6))
    bars = ax.barh(["background", "pet", "border"], share, color=MASK_COLORS, height=0.6)
    ax.bar_label(bars, labels=[f"{v * 100:.1f}%" for v in share], padding=3, color=TEXT2)
    ax.set(xlabel="share of training pixels", xlim=(0, max(share) * 1.2), title="Class pixel distribution")
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    fig.savefig(paths["figures"] / "class_distribution.png")
    plt.close(fig)
    from src.utils import save_json
    sp = pd.Series([s.species_name for s in data.samples("train")]).value_counts().to_dict()
    save_json({"train": len(data.samples("train")), "val": len(data.samples("val")),
               "test": len(data.samples("test")), "class_pixel_share_train": dict(zip(["background", "pet", "border"], share.tolist())),
               "train_species_counts": sp, "image_size": data.size}, paths["root"] / "dataset_stats.json")


def fig_augmentation(cfg, data, paths, n_aug=5):
    """One training image and mask under several random augmentations."""
    import torch
    from src.data import denormalize
    ds = data.dataset("train", augment=True)
    torch.manual_seed(cfg["seed"])
    img0, m0 = data.raw("train", int(data.index["train"][3]))
    fig, axes = plt.subplots(2, n_aug + 1, figsize=(2.1 * (n_aug + 1), 4.7))
    axes[0, 0].imshow(img0); axes[1, 0].imshow(m0, cmap=MASK_CMAP, vmin=0, vmax=2)
    axes[0, 0].set_title("original", fontsize=9)
    for c in range(1, n_aug + 1):
        x, y, _ = ds[3]
        axes[0, c].imshow(denormalize(x)); axes[1, c].imshow(y.numpy(), cmap=MASK_CMAP, vmin=0, vmax=2)
        axes[0, c].set_title(f"augmented #{c}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Data augmentation: crop, flip, rotation and colour jitter (mask follows the image)", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(paths["figures"] / "augmentation_examples.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def build_all(cfg: dict, data=None, with_models: bool = True) -> None:
    paths, res, hist = load_results(cfg)
    if not res:
        print("No results found, nothing to plot.")
        return
    write_tables(cfg, res, paths)
    fig_training_curves(cfg, hist, paths)
    fig_compare_curves(cfg, hist, paths)
    ab = cfg.get("ablations", {})
    for key, a in ab.items():
        fig_metric_bars(cfg, res, paths, a["runs"], f"bars_{key}.png", a["title"])
        fig_compare_curves(cfg, hist, paths, a["runs"], f"curves_{key}.png", a["title"])
    fig_metric_bars(cfg, res, paths, list(res), "bars_all.png", "Test metrics, all experiments")
    fig_aug_overfitting(cfg, hist, paths)
    fig_per_class(cfg, res, paths)
    best = best_experiment(res)
    baseline = "baseline_ce_aug" if "baseline_ce_aug" in res else None
    fig_confusion(cfg, res, paths, [n for n in (baseline, best) if n])
    fig_per_breed(cfg, paths, best)
    fig_size_vs_iou(cfg, paths, best)
    from src.utils import save_json
    save_json({"best_experiment_by_val_miou": best, "baseline": baseline}, paths["root"] / "summary.json")

    if with_models:
        try:
            if data is None:
                from src.data import PetData
                from src.utils import experiment_config
                data = PetData(experiment_config(cfg, best))
            fig_dataset(cfg, data, paths)
            fig_augmentation(cfg, data, paths)
            have = [n for n in (baseline, best) if n and (paths["runs"] / n / "best.pt").exists()]
            if have:
                fig_predictions(cfg, data, paths, res, have)
            if (paths["runs"] / best / "best.pt").exists():
                fig_failures(cfg, data, paths, best)
        except FileNotFoundError as e:
            print(f"Skipping qualitative figures (missing data/checkpoint): {e}")
    print(f"Tables -> {paths['tables']}\nFigures -> {paths['figures']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-models", action="store_true", help="skip figures needing data/checkpoints")
    args = ap.parse_args()
    cfg_path = setup(args.config)
    from src.utils import load_config
    build_all(load_config(cfg_path), with_models=not args.no_models)


if __name__ == "__main__":
    main()
