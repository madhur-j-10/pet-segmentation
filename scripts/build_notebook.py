"""Generate notebooks/colab_run.ipynb (kept as a script so the notebook is reproducible)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("""# Pet Image Segmentation: run all experiments on Google Colab

**Group:** Madhur Jain (24ucs116), Pallav Surana (24ucc187)

This notebook runs the full study from the repository: 6 training runs
(baseline CNN and U-Net/ResNet-18; with and without augmentation; CE, Dice and CE+Dice
losses), test-set evaluation, and every table and figure.

**Before you start:** *Runtime → Change runtime type → T4 GPU*.
Expected time on a T4: roughly 1–1.5 h in total. If Colab disconnects, re-run all cells:
finished experiments are skipped and an unfinished one resumes from its last epoch
(results are kept on Google Drive)."""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'No GPU: switch the runtime to T4 GPU'"),
    md("""## 1. Get the code
Option A: set `REPO_URL` to your GitHub repository.
Option B: leave it empty and upload `pet-segmentation.zip` (the repo folder zipped) with the file panel on the left."""),
    code("""REPO_URL = ""   # e.g. "https://github.com/<user>/pet-segmentation.git"

import os, subprocess
os.chdir("/content")
if not os.path.exists("/content/pet-segmentation"):
    if REPO_URL:
        subprocess.run(["git", "clone", REPO_URL, "pet-segmentation"], check=True)
    else:
        assert os.path.exists("/content/pet-segmentation.zip"), "Upload pet-segmentation.zip first"
        subprocess.run(["unzip", "-q", "pet-segmentation.zip", "-d", "/content"], check=True)
os.chdir("/content/pet-segmentation")
print(os.getcwd(), os.listdir())"""),
    md("""## 2. Keep results on Google Drive (survives disconnects)
`results/` becomes a link to `MyDrive/pet-segmentation-results`. Set `USE_DRIVE = False` to skip."""),
    code("""USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    target = "/content/drive/MyDrive/pet-segmentation-results"
    os.makedirs(target, exist_ok=True)
    if os.path.isdir("results") and not os.path.islink("results"):
        subprocess.run(f"cp -rn results/. {target}/ && rm -rf results", shell=True, check=True)
    if not os.path.exists("results"):
        os.symlink(target, "results")
print("results ->", os.path.realpath("results"))"""),
    code("!pip install -q -r requirements.txt"),
    md("## 3. Smoke test (about 1 min): checks the pipeline before the long run"),
    code("!python scripts/run_all.py --config configs/smoke.yaml --skip-figures"),
    md("""## 4. Full study (all 6 experiments + figures)
The dataset (about 800 MB) downloads automatically on the first run and is cached at 256×256."""),
    code("!python scripts/run_all.py --config configs/default.yaml"),
    md("## 5. Results"),
    code("""from IPython.display import Markdown, Image, display
display(Markdown(open("results/tables/results.md").read()))
for f in ["curves_all_val_miou.png", "bars_A1_architecture.png", "bars_A2_augmentation.png",
          "bars_A3_loss.png", "qualitative_predictions.png", "failure_cases.png"]:
    p = f"results/figures/{f}"
    if os.path.exists(p):
        display(Image(p, width=900))"""),
    md("""## 6. Download the results
`results_no_ckpt.zip` (small: metrics, histories, tables, figures) is what the report and
slides are built from. `checkpoints.zip` holds the best model weights (about 55 MB each)."""),
    code("""subprocess.run("cd results && zip -qr /content/results_no_ckpt.zip . -x '*.pt'", shell=True, check=True)
subprocess.run("cd results && zip -qr /content/checkpoints.zip runs -i '*best.pt'", shell=True, check=True)
from google.colab import files
files.download("/content/results_no_ckpt.zip")
files.download("/content/checkpoints.zip")"""),
]
nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
               "kernelspec": {"name": "python3", "display_name": "Python 3"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_run.ipynb"
nbf.write(nb, out)
print("wrote", out)
