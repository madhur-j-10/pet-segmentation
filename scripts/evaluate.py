"""Evaluate trained checkpoints (best.pt) on the held-out test set.

    python scripts/evaluate.py --config configs/default.yaml              # all experiments
    python scripts/evaluate.py --config configs/default.yaml --exp unet_ce_aug
"""
import argparse

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--exp", nargs="*", help="experiment names (default: all with a checkpoint)")
    args = ap.parse_args()
    cfg_path = setup(args.config)

    from src.data import PetData
    from src.engine import evaluate_experiment
    from src.utils import experiment_config, load_config, results_paths

    cfg = load_config(cfg_path)
    names = args.exp or list(cfg["experiments"])
    data = None
    for name in names:
        exp = experiment_config(cfg, name)
        if not (results_paths(exp)["runs"] / name / "best.pt").exists():
            print(f"[{name}] no checkpoint, skipped")
            continue
        data = data or PetData(exp)
        evaluate_experiment(exp, data)


if __name__ == "__main__":
    main()
