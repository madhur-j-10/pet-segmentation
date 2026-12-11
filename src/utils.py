"""Small helpers: config loading, seeding, device selection, JSON I/O."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def deep_update(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` and return it."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML config. A config may name a parent with `inherit: other.yaml`;
    the parent is loaded first and this file's values override it."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_update(load_config(path.parent / parent), cfg)
    return cfg


def experiment_config(cfg: dict, exp_name: str) -> dict:
    """Return the full settings for one experiment: the shared defaults with the
    experiment's own overrides (model / loss / augmentation ...) merged on top."""
    if exp_name not in cfg["experiments"]:
        raise KeyError(f"Unknown experiment '{exp_name}'. "
                       f"Available: {list(cfg['experiments'])}")
    exp = deep_update({k: v for k, v in cfg.items() if k != "experiments"},
                      cfg["experiments"][exp_name])
    exp["name"] = exp_name
    return exp


# --------------------------------------------------------------------------- #
# Reproducibility and hardware
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Fully deterministic cuDNN is slower; benchmark mode is the fast default.
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: give every worker its own reproducible seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | os.PathLike):
    with open(path) as f:
        return json.load(f)


def results_paths(cfg: dict) -> dict:
    """All output locations, derived from `output_dir` in the config."""
    root = Path(cfg["output_dir"])
    paths = {
        "root": root,
        "splits": root / "splits",
        "runs": root / "runs",
        "metrics": root / "metrics",
        "tables": root / "tables",
        "figures": root / "figures",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
