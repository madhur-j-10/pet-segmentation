"""Oxford-IIIT Pet: download, split, cache and PyTorch dataset with augmentation.

Ground-truth masks come from the dataset's *trimaps*. Each trimap pixel is
1 = pet, 2 = background, 3 = border/uncertain. We turn them into 3-class masks:

    0 = background, 1 = pet, 2 = border

Pipeline
--------
1. `download_dataset`  fetch images.tar.gz + annotations.tar.gz (about 800 MB).
2. `read_split_file`   read the official trainval / test lists (3680 / 3669 images).
3. `make_splits`       split trainval into train/val, stratified by breed; the
                       official test list is kept as the held-out test set.
4. `build_cache`       resize every image (bilinear) and mask (nearest) once to
                       S x S and store them as uint8 .npy files. Each epoch
                       then reads memory-mapped arrays and skips JPEG decoding,
                       which is often the bottleneck on Colab (2 CPU cores).
5. `PetSegDataset`     applies augmentation (train only) and ImageNet normalisation.
"""
from __future__ import annotations

import hashlib
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T
from tqdm import tqdm

from .utils import seed_worker

# Official host first, then a byte-identical Hugging Face mirror (the Oxford
# server can be very slow from some networks). Files are checked against the
# official MD5 sums (same ones torchvision uses), so a mirror cannot change the data.
MIRRORS = [
    "https://thor.robots.ox.ac.uk/datasets/pets/{}",
    "https://huggingface.co/datasets/xingslong/oxford-iiit-pet/resolve/main/{}",
]
MD5 = {"images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
       "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f"}
CLASS_NAMES = ["background", "pet", "border"]
NUM_CLASSES = len(CLASS_NAMES)
# trimap value -> our label (index 0 is unused, trimaps use 1..3)
TRIMAP_TO_LABEL = np.array([0, 1, 0, 2], dtype=np.uint8)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 1. Download
# --------------------------------------------------------------------------- #
def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(fname: str, dest: Path, min_speed_kbs: int = 300) -> None:
    """Try each mirror in turn; give up on a mirror slower than `min_speed_kbs`."""
    for template in MIRRORS:
        url = template.format(fname)
        print(f"Downloading {url}")
        tmp = dest.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=30) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                bar = tqdm(total=total, unit="B", unit_scale=True, desc=fname)
                t0, done = time.time(), 0
                while chunk := r.read(1 << 20):
                    f.write(chunk); done += len(chunk); bar.update(len(chunk))
                    elapsed = time.time() - t0
                    if elapsed > 30 and done / elapsed < min_speed_kbs * 1024:
                        raise IOError(f"too slow ({done / elapsed / 1024:.0f} KB/s)")
                bar.close()
            if md5sum(tmp) != MD5[fname]:
                raise IOError("MD5 mismatch")
            tmp.rename(dest)
            return
        except Exception as e:                       # try the next mirror
            print(f"  failed: {e}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {fname} from any mirror. Download it manually "
                       f"into {dest.parent} (see README).")


def download_dataset(data_dir: str | Path) -> Path:
    """Download and extract the dataset into `data_dir` (skipped if present)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in MD5:
        target_dir = data_dir / fname.split(".")[0]          # images/ or annotations/
        if target_dir.exists() and any(target_dir.iterdir()):
            continue
        archive = data_dir / fname
        if not archive.exists():
            _fetch(fname, archive)
        print(f"Extracting {archive} ...")
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(data_dir, filter="data")     # safe extraction (Py >= 3.11.4)
            except TypeError:
                tar.extractall(data_dir)
    return data_dir


# --------------------------------------------------------------------------- #
# 2-3. Official lists and our train/val/test split
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    name: str        # e.g. "Abyssinian_100"
    class_id: int    # breed id 1..37
    species: int     # 1 = cat, 2 = dog

    @property
    def breed(self) -> str:
        return self.name.rsplit("_", 1)[0]

    @property
    def species_name(self) -> str:
        return "cat" if self.species == 1 else "dog"


def read_split_file(data_dir: str | Path, split: str) -> list[Sample]:
    """Read annotations/{trainval,test}.txt. Each line is: name class_id species breed_id."""
    path = Path(data_dir) / "annotations" / f"{split}.txt"
    samples = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            name, class_id, species, _ = line.split()
            samples.append(Sample(name, int(class_id), int(species)))
    return samples


def make_splits(data_dir: str | Path, val_fraction: float, seed: int) -> dict[str, list[Sample]]:
    """Split the official trainval list into train/val, stratified by breed.
    The split depends only on `seed`, so every experiment uses the same images."""
    trainval = read_split_file(data_dir, "trainval")
    test = read_split_file(data_dir, "test")
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cid in sorted({s.class_id for s in trainval}):
        group = [s for s in trainval if s.class_id == cid]
        order = rng.permutation(len(group))
        n_val = max(1, round(len(group) * val_fraction))
        val += [group[i] for i in order[:n_val]]
        train += [group[i] for i in order[n_val:]]
    return {"train": train, "val": val, "test": test}


def subsample(samples: list[Sample], max_n: int | None, seed: int) -> list[Sample]:
    """Optional deterministic subset, used for quick CPU smoke tests."""
    if not max_n or max_n >= len(samples):
        return samples
    idx = np.random.default_rng(seed).permutation(len(samples))[:max_n]
    return [samples[i] for i in sorted(idx)]


def save_split_lists(splits: dict[str, list[Sample]], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, samples in splits.items():
        with open(out_dir / f"{split}.txt", "w") as f:
            f.writelines(f"{s.name} {s.class_id} {s.species}\n" for s in samples)


# --------------------------------------------------------------------------- #
# 4. Resized uint8 cache
# --------------------------------------------------------------------------- #
def load_pair(data_dir: Path, name: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Load one image and its trimap, resize both to size x size, map trimap -> labels."""
    img = Image.open(data_dir / "images" / f"{name}.jpg").convert("RGB")   # a few are RGBA/grey
    tri = Image.open(data_dir / "annotations" / "trimaps" / f"{name}.png")
    img = img.resize((size, size), Image.BILINEAR)
    tri = tri.resize((size, size), Image.NEAREST)        # never interpolate labels
    mask = TRIMAP_TO_LABEL[np.asarray(tri, dtype=np.uint8)]
    return np.asarray(img, dtype=np.uint8), mask


def build_cache(data_dir: str | Path, samples: list[Sample], size: int, tag: str):
    """Build (once) and memory-map the cache for a list of samples.
    Returns (images [N,S,S,3] uint8, masks [N,S,S] uint8, names)."""
    data_dir = Path(data_dir)
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    img_f, mask_f, names_f = (cache_dir / f"{tag}_{size}_{k}" for k in
                              ("images.npy", "masks.npy", "names.txt"))
    names = [s.name for s in samples]
    if names_f.exists() and names_f.read_text().split() == names and img_f.exists():
        return np.load(img_f, mmap_mode="r"), np.load(mask_f, mmap_mode="r"), names

    images = np.lib.format.open_memmap(img_f, "w+", np.uint8, (len(names), size, size, 3))
    masks = np.lib.format.open_memmap(mask_f, "w+", np.uint8, (len(names), size, size))
    for i, name in enumerate(tqdm(names, desc=f"Caching {tag} @ {size}px")):
        images[i], masks[i] = load_pair(data_dir, name, size)
    images.flush(); masks.flush()
    names_f.write_text("\n".join(names))
    del images, masks
    return np.load(img_f, mmap_mode="r"), np.load(mask_f, mmap_mode="r"), names


# --------------------------------------------------------------------------- #
# 5. Dataset + augmentation
# --------------------------------------------------------------------------- #
def build_augmentation(size: int, aug_cfg: dict) -> T.Compose:
    """Augmentations for training. torchvision v2 transforms apply the same
    geometric change to the image and the mask (nearest-neighbour for the mask),
    and apply photometric changes (colour jitter) to the image only."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=tuple(aug_cfg["crop_scale"]), antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.RandomRotation(aug_cfg["rotation_deg"],
                                        fill={tv_tensors.Image: 0, tv_tensors.Mask: 0})],
                      p=aug_cfg["rotation_p"]),
        T.ColorJitter(brightness=aug_cfg["jitter"], contrast=aug_cfg["jitter"],
                      saturation=aug_cfg["jitter"], hue=aug_cfg["hue"]),
    ])


class PetSegDataset(Dataset):
    """Returns (normalised float image [3,S,S], long mask [S,S], index)."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, indices: np.ndarray,
                 augment: T.Compose | None = None):
        self.images, self.masks, self.indices = images, masks, np.asarray(indices)
        self.augment = augment
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        img = tv_tensors.Image(torch.from_numpy(np.array(self.images[j])).permute(2, 0, 1))
        mask = tv_tensors.Mask(torch.from_numpy(np.array(self.masks[j])))
        if self.augment is not None:
            img, mask = self.augment(img, mask)
        img = self.normalize(img.float() / 255.0)
        return img.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor).long(), j


def denormalize(img: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalised tensor -> [H,W,3] float image in [0,1] for plotting."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


# --------------------------------------------------------------------------- #
# Putting it together
# --------------------------------------------------------------------------- #
class PetData:
    """Owns the splits and caches; hands out datasets and loaders."""

    def __init__(self, cfg: dict, splits_dir: str | Path | None = None):
        d = cfg["data"]
        self.cfg, self.size = cfg, d["image_size"]
        self.data_dir = Path(d["root"])
        if d.get("download", True):
            download_dataset(self.data_dir)
        splits = make_splits(self.data_dir, d["val_fraction"], cfg["seed"])
        splits = {k: subsample(v, d.get(f"max_{k}"), cfg["seed"]) for k, v in splits.items()}
        self.splits = splits
        if splits_dir:
            save_split_lists(splits, splits_dir)

        # train+val share one cache (both come from trainval); test has its own.
        tv = splits["train"] + splits["val"]
        self.tv_images, self.tv_masks, _ = build_cache(self.data_dir, tv, self.size, self._tag("trainval", tv))
        self.te_images, self.te_masks, _ = build_cache(self.data_dir, splits["test"], self.size,
                                                       self._tag("test", splits["test"]))
        n_tr = len(splits["train"])
        self.index = {"train": np.arange(n_tr), "val": np.arange(n_tr, len(tv)),
                      "test": np.arange(len(splits["test"]))}

    def _tag(self, base: str, samples: list[Sample]) -> str:
        # A different subset (smoke test) must not overwrite the full cache.
        full = {"trainval": 3680, "test": 3669}[base]
        return base if len(samples) == full else f"{base}-sub{len(samples)}"

    def samples(self, split: str) -> list[Sample]:
        return self.splits[split]

    def dataset(self, split: str, augment: bool = False) -> PetSegDataset:
        aug = build_augmentation(self.size, self.cfg["augmentation"]) if augment else None
        if split == "test":
            return PetSegDataset(self.te_images, self.te_masks, self.index["test"], aug)
        return PetSegDataset(self.tv_images, self.tv_masks, self.index[split], aug)

    def loader(self, split: str, augment: bool = False, shuffle: bool = False) -> DataLoader:
        t = self.cfg["train"]
        g = torch.Generator().manual_seed(self.cfg["seed"])
        return DataLoader(self.dataset(split, augment), batch_size=t["batch_size"],
                          shuffle=shuffle, num_workers=t["num_workers"],
                          pin_memory=torch.cuda.is_available(), drop_last=False,
                          worker_init_fn=seed_worker, generator=g,
                          persistent_workers=t["num_workers"] > 0)

    def raw(self, split: str, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Un-augmented uint8 image and mask (for figures). `j` is a cache index."""
        if split == "test":
            return np.array(self.te_images[j]), np.array(self.te_masks[j])
        return np.array(self.tv_images[j]), np.array(self.tv_masks[j])

    def sample_for(self, split: str, j: int) -> Sample:
        """Map a cache index back to its Sample metadata."""
        if split == "test":
            return self.splits["test"][j]
        return (self.splits["train"] + self.splits["val"])[j]
