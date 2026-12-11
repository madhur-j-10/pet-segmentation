"""Run the complete study: train + test-evaluate every experiment, then build
all tables and figures. Finished experiments are skipped, and an interrupted one
resumes from its last epoch, so this is safe to re-run after a Colab disconnect.

    python scripts/run_all.py --config configs/default.yaml
    python scripts/run_all.py --config configs/smoke.yaml          # 2-minute CPU check
"""
import argparse
import time

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", nargs="*", help="run only these experiments")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()
    cfg_path = setup(args.config)

    from src.data import PetData
    from src.engine import evaluate_experiment, train_experiment
    from src.utils import experiment_config, load_config, results_paths, save_json

    cfg = load_config(cfg_path)
    names = args.only or list(cfg["experiments"])
    t_start = time.time()
    data, timings = None, {}
    for name in names:
        exp = experiment_config(cfg, name)
        paths = results_paths(exp)
        data = data or PetData(exp, splits_dir=paths["splits"])   # same data for every run
        t0 = time.time()
        if not (paths["runs"] / name / "DONE").exists():
            train_experiment(exp, data)
        if not (paths["metrics"] / f"{name}_test.json").exists():
            evaluate_experiment(exp, data)
        timings[name] = round(time.time() - t0, 1)
        print(f"== {name} finished in {timings[name]/60:.1f} min ==")

    save_json({"wall_clock_s_this_session": timings,
               "total_s_this_session": round(time.time() - t_start, 1)},
              results_paths(cfg)["root"] / "timings_last_session.json")

    if not args.skip_figures:
        from make_figures import build_all
        build_all(cfg, data)


if __name__ == "__main__":
    main()
