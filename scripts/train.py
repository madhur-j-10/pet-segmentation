"""Train one experiment.

    python scripts/train.py --config configs/default.yaml --exp unet_ce_aug
"""
import argparse

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--exp", required=True, help="experiment name from the config")
    ap.add_argument("--epochs", type=int, help="override number of epochs")
    args = ap.parse_args()
    cfg_path = setup(args.config)

    from src.data import PetData
    from src.engine import evaluate_experiment, train_experiment
    from src.utils import experiment_config, load_config, results_paths

    exp = experiment_config(load_config(cfg_path), args.exp)
    if args.epochs:
        exp["train"]["epochs"] = args.epochs
    data = PetData(exp, splits_dir=results_paths(exp)["splits"])
    train_experiment(exp, data)
    evaluate_experiment(exp, data)


if __name__ == "__main__":
    main()
