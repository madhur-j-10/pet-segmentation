"""Write the headline results table into README.md (between the RESULTS markers).

    python scripts/update_readme.py [--config configs/default.yaml]
"""
import argparse
import re
from pathlib import Path

from _common import ROOT, setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg_path = setup(args.config)
    import pandas as pd
    from src.utils import load_config, results_paths
    cfg = load_config(cfg_path)
    paths = results_paths(cfg)
    df = pd.read_csv(paths["tables"] / "all_results.csv")
    lines = ["**Test-set results** (3,669 official test images, 256×256, single run each, seed 42; "
             "best value per column in bold):", "",
             "| Model | mIoU | mDice | Pixel acc. | Precision | Recall | IoU pet | IoU border |",
             "|---|---|---|---|---|---|---|---|"]
    cols = ["mIoU", "mDice", "PixelAcc", "Precision", "Recall", "IoU_pet", "IoU_border"]
    best = {c: df[c].max() for c in cols}
    for _, r in df.iterrows():
        cells = [f"**{r[c]:.3f}**" if abs(r[c] - best[c]) < 1e-12 else f"{r[c]:.3f}" for c in cols]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    lines += ["", "Full tables: [`results/tables/results.md`](results/tables/results.md) · "
              "figures: [`results/figures/`](results/figures/) · report: "
              "[`report/Pet_Segmentation_Report.pdf`](report/Pet_Segmentation_Report.pdf)", "",
              "![Predictions](results/figures/qualitative_predictions.png)"]
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->",
                 "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n<!-- RESULTS:END -->", text, flags=re.S)
    readme.write_text(new)
    print("README.md updated")


if __name__ == "__main__":
    main()
