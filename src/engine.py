"""Training and evaluation loops.

`train_experiment` trains one experiment and writes, under results/runs/<exp>/:
    config.yaml   the exact settings used
    history.csv   one row per epoch (losses, val metrics, lr, time)
    best.pt       weights with the highest validation mIoU  (model selection)
    last.pt       full training state, used to resume after a Colab disconnect

`evaluate_experiment` loads best.pt and scores the held-out test set, writing
results/metrics/<exp>_test.json and <exp>_per_image.csv.
"""
from __future__ import annotations

import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from .data import NUM_CLASSES, PetData
from .losses import build_loss
from .metrics import ConfusionMatrix, per_image_scores
from .models import build_model
from .utils import count_parameters, get_device, results_paths, save_json, seed_everything

HISTORY_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "val_miou", "val_mdice",
                  "val_pixel_acc", "val_pet_iou", "epoch_time_s"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_optimizer(model: nn.Module, t: dict) -> torch.optim.Optimizer:
    """AdamW. A pretrained encoder gets a smaller learning rate
    (lr * encoder_lr_mult) so fine-tuning does not destroy ImageNet features."""
    if hasattr(model, "encoder_parameters"):
        enc = list(model.encoder_parameters())
        enc_ids = {id(p) for p in enc}
        rest = [p for p in model.parameters() if id(p) not in enc_ids]
        groups = [{"params": enc, "lr": t["lr"] * t.get("encoder_lr_mult", 1.0)},
                  {"params": rest, "lr": t["lr"]}]
    else:
        groups = [{"params": model.parameters(), "lr": t["lr"]}]
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def make_scheduler(opt, t: dict, steps_per_epoch: int):
    """Linear warm-up for `warmup_epochs`, then cosine decay to 0, stepped per batch."""
    total = t["epochs"] * steps_per_epoch
    warm = int(t.get("warmup_epochs", 0) * steps_per_epoch)

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def autocast_ctx(device: torch.device, enabled: bool):
    # Mixed precision (fp16) only on CUDA: ~2x faster on Colab T4, no effect on CPU runs.
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def run_eval(model, loader, device, criterion=None, amp=False, per_image=False):
    """Evaluate on a loader. Returns metrics dict (+ mean loss, + per-image rows)."""
    model.eval()
    cm = ConfusionMatrix(NUM_CLASSES, device)
    loss_sum, n, rows = 0.0, 0, []
    for x, y, idx in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits.float(), y).item() * x.size(0)
        n += x.size(0)
        pred = logits.argmax(1)
        cm.update(pred, y)
        if per_image:
            s = per_image_scores(pred, y)
            rows += [{"index": int(i), **{k: v[b] for k, v in s.items()}}
                     for b, i in enumerate(idx.tolist())]
    out = cm.compute()
    if criterion is not None:
        out["loss"] = loss_sum / max(n, 1)
    if per_image:
        out["rows"] = rows
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_experiment(exp: dict, data: PetData | None = None, verbose: bool = True) -> Path:
    paths = results_paths(exp)
    run_dir = paths["runs"] / exp["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(exp, f, sort_keys=False)

    seed_everything(exp["seed"], exp.get("deterministic", False))
    device = get_device(exp.get("device", "auto"))
    data = data or PetData(exp, splits_dir=paths["splits"])
    t = exp["train"]
    train_loader = data.loader("train", augment=exp["augmentation"]["enabled"], shuffle=True)
    val_loader = data.loader("val")

    model = build_model(exp["model"], NUM_CLASSES).to(device)
    criterion = build_loss(exp["loss"])
    opt = make_optimizer(model, t)
    sched = make_scheduler(opt, t, len(train_loader))
    use_amp = t.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, history = 1, -1.0, []
    last_f, best_f = run_dir / "last.pt", run_dir / "best.pt"
    if last_f.exists():                                    # resume an interrupted run
        state = torch.load(last_f, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]
        if verbose:
            print(f"[{exp['name']}] resuming from epoch {start_epoch}")

    if verbose:
        print(f"[{exp['name']}] device={device} params={count_parameters(model)/1e6:.2f}M "
              f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} amp={use_amp}")

    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        bar = tqdm(train_loader, desc=f"{exp['name']} ep {epoch}/{t['epochs']}",
                   leave=False, disable=not verbose)
        for x, y, _ in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)            # loss in fp32 for stability
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
            bar.set_postfix(loss=f"{loss.item():.3f}")

        val = run_eval(model, val_loader, device, criterion, use_amp)
        row = {"epoch": epoch, "lr": opt.param_groups[-1]["lr"], "train_loss": loss_sum / n,
               "val_loss": val["loss"], "val_miou": val["miou"], "val_mdice": val["mdice"],
               "val_pixel_acc": val["pixel_acc"], "val_pet_iou": val["per_class"]["pet"]["iou"],
               "epoch_time_s": time.time() - t0}
        history.append(row)
        if val["miou"] > best:
            best = val["miou"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_miou": best,
                        "model_cfg": exp["model"]}, best_f)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, last_f)
        with open(run_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            w.writeheader(); w.writerows(history)
        if verbose:
            print(f"[{exp['name']}] ep {epoch:3d} | train {row['train_loss']:.4f} | "
                  f"val {row['val_loss']:.4f} | mIoU {row['val_miou']:.4f} | "
                  f"pet IoU {row['val_pet_iou']:.4f} | {row['epoch_time_s']:.1f}s")

    (run_dir / "DONE").write_text(f"best_val_miou={best:.6f}\n")
    return run_dir


# --------------------------------------------------------------------------- #
# Test-set evaluation
# --------------------------------------------------------------------------- #
def load_trained(exp: dict, device) -> tuple[nn.Module, dict]:
    ckpt_f = results_paths(exp)["runs"] / exp["name"] / "best.pt"
    state = torch.load(ckpt_f, map_location=device, weights_only=False)
    cfg = dict(exp["model"], pretrained=False)          # weights come from the checkpoint
    model = build_model(cfg, NUM_CLASSES).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


@torch.no_grad()
def measure_speed(model, device, size: int, batch: int = 8, iters: int = 10) -> float:
    """Inference throughput in images / second (forward pass only)."""
    x = torch.randn(batch, 3, size, size, device=device)
    for _ in range(2):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return batch * iters / (time.time() - t0)


def evaluate_experiment(exp: dict, data: PetData, verbose: bool = True) -> dict:
    paths = results_paths(exp)
    device = get_device(exp.get("device", "auto"))
    model, state = load_trained(exp, device)
    amp = exp["train"].get("amp", True)
    test = run_eval(model, data.loader("test"), device, per_image=True, amp=amp)
    rows = test.pop("rows")

    # per-image CSV with breed/species, for failure-case and per-breed analysis
    with open(paths["metrics"] / f"{exp['name']}_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "name", "breed", "species", "pet_iou", "pixel_acc", "pet_fraction"])
        for r in rows:
            s = data.sample_for("test", r["index"])
            w.writerow([r["index"], s.name, s.breed, s.species_name,
                        f"{r['pet_iou']:.5f}", f"{r['pixel_acc']:.5f}", f"{r['pet_fraction']:.5f}"])

    result = {
        "experiment": exp["name"], "model": exp["model"]["name"], "loss": exp["loss"]["name"],
        "augmentation": exp["augmentation"]["enabled"],
        "pretrained": exp["model"].get("pretrained", False) if exp["model"]["name"] == "unet_resnet" else False,
        "best_epoch": state["epoch"], "best_val_miou": state["val_miou"],
        "params_m": count_parameters(model) / 1e6,
        "inference_img_per_s": measure_speed(model, device, exp["data"]["image_size"]),
        "device": str(device), "image_size": exp["data"]["image_size"],
        "n_test_images": len(rows),
        "test": test,
    }
    save_json(result, paths["metrics"] / f"{exp['name']}_test.json")
    if verbose:
        print(f"[{exp['name']}] TEST mIoU {test['miou']:.4f} | mDice {test['mdice']:.4f} | "
              f"PixAcc {test['pixel_acc']:.4f} | P {test['mprecision']:.4f} | R {test['mrecall']:.4f}")
    return result
