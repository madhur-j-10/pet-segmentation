"""Make the title-slide image: test photos (top) and the best model's predicted masks (bottom).

    python scripts/make_cover_image.py [--config configs/default.yaml] [--names pug_57 Siamese_30 shiba_inu_71]

Needs the raw dataset (data/) and the best model's checkpoint (results/runs/<exp>/best.pt).
Writes results/figures/cover.png, which make_slides.py puts on the title slide.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from _common import setup

DEFAULT_NAMES = ["pug_57", "Siamese_30", "shiba_inu_71"]
MASK_RGB = np.array([[0x2b, 0x2b, 0x2b], [0x25, 0x7d, 0xe0], [0xf2, 0xa6, 0x00]], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES, help="test image names (without .jpg)")
    ap.add_argument("--tile", type=int, default=420, help="tile size in pixels")
    args = ap.parse_args()
    cfg_path = setup(args.config)

    from src.data import IMAGENET_MEAN, IMAGENET_STD
    from src.engine import load_trained
    from src.utils import experiment_config, load_config, load_json, results_paths

    cfg = load_config(cfg_path)

    paths = results_paths(cfg)
    best = load_json(paths["root"] / "summary.json")["best_experiment_by_val_miou"]
    exp = experiment_config(cfg, best)
    device = torch.device("cpu")
    model, _ = load_trained(exp, device)
    size = exp["data"]["image_size"]
    img_dir = Path(exp["data"]["root"]) / "images"

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    T, gap = args.tile, args.tile // 14
    n = len(args.names)
    sheet = Image.new("RGB", (n * T + (n - 1) * gap, 2 * T + gap), "white")
    for i, name in enumerate(args.names):
        f = img_dir / f"{name}.jpg"
        if not f.exists():
            sys.exit(f"missing image: {f}")
        raw = Image.open(f).convert("RGB").resize((size, size), Image.BILINEAR)
        x = (np.asarray(raw, dtype=np.float32) / 255.0 - mean) / std
        with torch.no_grad():
            logits = model(torch.from_numpy(x.transpose(2, 0, 1))[None])
        pred = logits.argmax(1)[0].numpy()
        img = np.asarray(raw, dtype=np.float32)
        ov = img.copy()
        sel = pred > 0
        ov[sel] = 0.45 * img[sel] + 0.55 * MASK_RGB[pred[sel]]
        ov[~sel] = 0.55 * img[~sel]                      # dim the background so the pet stands out
        top = raw.resize((T, T), Image.LANCZOS)
        bot = Image.fromarray(ov.clip(0, 255).astype(np.uint8)).resize((T, T), Image.LANCZOS)
        sheet.paste(top, (i * (T + gap), 0))
        sheet.paste(bot, (i * (T + gap), T + gap))
    out = paths["figures"] / "cover.png"
    sheet.save(out)
    print(f"Cover image written to {out} (model: {best})")


if __name__ == "__main__":
    main()
