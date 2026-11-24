"""Patch-plane samples with signed focus offsets, read from the released OME-TIFF fields.

BIFOCAL_DATA points to the release (default ./data). Reading a patch from an OME-TIFF decodes the whole plane, so
`python dataset.py` can write an uncompressed .npy copy of every field to BIFOCAL_CACHE (default <data parent>/cache/<data
name>, about twice the size of the release), which Patches then uses.

    from dataset import Patches, samples

    df = samples()
    ds = Patches(df[df.scanner == "olympus-vs200"])
"""

import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset

DATA = Path(os.environ.get("BIFOCAL_DATA", "data")).expanduser()
CACHE = Path(os.environ.get("BIFOCAL_CACHE", DATA.parent / "cache" / DATA.name)).expanduser()
PATCH = 224
SCANNERS = ["hamamatsu-s60", "olympus-vs200"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def split(slide_id: str) -> str:
    """Slide 05 of every tissue-stain group is the test set, slides 01 to 04 are folds 1 to 4."""
    n = int(slide_id[-2:])
    return "test" if n == 5 else f"fold{n}"


def samples(labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per patch and plane, with offset_um = z - best focus and the split."""
    if labels is None:
        labels = pd.read_csv(DATA / "labels.csv")
    fields = pd.read_csv(DATA / "fields.csv")[["field_id", "scanner", "mpp_um", "z_min_um", "z_step_um", "n_planes"]]
    cols = ["field_id", "slide_id", "tissue", "stain", "scanner", "patch_row", "patch_col", "x0_px", "y0_px", "flat",
            "edge", "best_z_um"]
    d = labels[cols].merge(fields)
    n = fields.n_planes.iloc[0]
    assert (fields.n_planes == n).all()
    d = d.loc[d.index.repeat(n)].assign(plane=np.tile(np.arange(n), len(d)))
    d["z_um"] = (d.z_min_um + d.plane * d.z_step_um).round(4)
    d["offset_um"] = d.z_um - d.best_z_um
    d["split"] = d.slide_id.map(split)
    return d.drop(columns=["z_min_um", "z_step_um", "n_planes", "best_z_um"]).reset_index(drop=True)


class Patches(Dataset):
    """Returns (uint8 3 x patch x patch tensor, offset_um) per sample; normalise with normalize() on the GPU.

    aug is applied to the uint8 HWC image (e.g. an albumentations Compose). patch and mpp must match the labels: with
    mpp, a native region of round(patch * mpp / mpp_um) px is resampled to patch px, as in labels.py --mpp.
    """

    def __init__(self, df: pd.DataFrame, aug=None, patch: int = PATCH, mpp: float | None = None):
        self.df, self.aug, self.patch, self.mpp = df.reset_index(drop=True), aug, patch, mpp
        self.stacks = {}

    def plane(self, field_id: str, scanner: str, z: int) -> np.ndarray:
        # One handle per worker process: a TIFF file handle must not be shared across forked DataLoader workers.
        key = (field_id, scanner, os.getpid())
        if key not in self.stacks:
            npy = CACHE / scanner / f"{field_id}.npy"
            if npy.exists():
                self.stacks[key] = np.load(npy, mmap_mode="r")
            else:
                self.stacks[key] = tifffile.TiffFile(DATA / scanner / f"{field_id}.ome.tif").pages
        stack = self.stacks[key]
        return stack[z] if isinstance(stack, np.ndarray) else stack[z].asarray()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        p = self.patch
        c = p if self.mpp is None else round(p * self.mpp / r.mpp_um)
        img = np.array(self.plane(r.field_id, r.scanner, r.plane)[r.y0_px:r.y0_px + c, r.x0_px:r.x0_px + c])
        if c != p:
            img = cv2.resize(img, (p, p), interpolation=cv2.INTER_AREA)
        if self.aug:
            img = self.aug(image=img)["image"]
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, torch.tensor(r.offset_um, dtype=torch.float32)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8 NCHW batch to ImageNet-normalised float."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std


def cache_field(row: dict):
    out = CACHE / row["scanner"] / f"{row['field_id']}.npy"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, tifffile.imread(DATA / row["file"]))
    tmp.rename(out)


if __name__ == "__main__":
    fields = pd.read_csv(DATA / "fields.csv")
    with Pool(6) as pool:
        pool.map(cache_field, fields.to_dict("records"))
    df = samples()
    assert df.groupby("split").slide_id.nunique().to_dict() == {f"fold{k}": 4 for k in range(1, 5)} | {"test": 4}
    x, _ = Patches(df.sample(1, random_state=0))[0]
    assert x.shape == (3, PATCH, PATCH) and x.dtype == torch.uint8
    print(f"{len(fields)} fields cached in {CACHE}, {len(df)} samples")
