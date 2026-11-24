"""Baseline: ConvNeXt-Tiny regressing the signed focus offset from one patch.

For each scanner and development fold k, a model is trained on the other three folds of that scanner, the epoch with
the lowest MAE on fold k is kept as model.pt, and the test slides of both scanners are predicted. All patches are
used, including flat and edge ones. With --mpp, a scanner already at that pixel size (patches not resampled, as the
Hamamatsu at 0.23 um) is not retrained: its native models predict the resampled test slides.

    python train.py              # runs/native/<scanner>/fold<k>/{model.pt,val.csv,preds.csv}
    python train.py --mpp 0.23   # runs/mpp0.23/..., needs labels.py --mpp 0.23 and the native Hamamatsu models

Both update runs/summary.csv: test MAE (mean, min and max over the folds) and wrong-direction rate per training and
test scanner.
"""

import argparse
import copy
import random
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import DATA, PATCH, SCANNERS, Patches, normalize, samples
from labels import labels_name, native_px

RUNS = Path(__file__).parent / "runs"
EPOCHS = 10
LR = 1e-4
AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=1.0),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.8),
])


def predict(model: nn.Module, df: pd.DataFrame, mpp: float | None) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in DataLoader(Patches(df, mpp=mpp), batch_size=256, num_workers=20, pin_memory=True):
            x = normalize(x.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
            preds.append(model(x).squeeze(1).float().cpu().numpy())
    return np.concatenate(preds)


def train(s: pd.DataFrame, scanner: str, fold: int, out: Path, mpp: float | None) -> nn.Module:
    out.mkdir(parents=True, exist_ok=True)
    random.seed(fold)
    np.random.seed(fold)
    torch.manual_seed(fold)

    dev = s[(s.scanner == scanner) & (s.split != "test")]
    train_df, val_df = dev[dev.split != f"fold{fold}"], dev[dev.split == f"fold{fold}"]
    loader = DataLoader(Patches(train_df, AUG, mpp=mpp), batch_size=64, shuffle=True, drop_last=True, num_workers=20,
                        persistent_workers=True, pin_memory=True, generator=torch.Generator().manual_seed(fold))

    model = convnext(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, epochs=EPOCHS, steps_per_epoch=len(loader),
                                                pct_start=0.3)
    loss_fn = nn.L1Loss()

    log, best = [], None
    for epoch in range(EPOCHS):
        model.train()
        total = torch.zeros((), device="cuda")
        for x, y in loader:
            x = normalize(x.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x).squeeze(1).float(), y.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
        val_mae = np.abs(predict(model, val_df, mpp) - val_df.offset_um.to_numpy()).mean()
        log.append({"epoch": epoch, "loss": total.item() / len(loader), "val_mae": val_mae})
        print(f"{out} epoch {epoch}: loss {log[-1]['loss']:.4f}, val MAE {val_mae:.4f}", flush=True)
        if best is None or val_mae <= best[0]:
            best = (val_mae, copy.deepcopy(model.state_dict()))

    pd.DataFrame(log).to_csv(out / "val.csv", index=False)
    torch.save(best[1], out / "model.pt")
    model.load_state_dict(best[1])
    return model


def convnext(pretrained: bool = False) -> nn.Module:
    model = timm.create_model("convnext_tiny.fb_in1k", pretrained=pretrained, num_classes=1)
    return model.cuda().to(memory_format=torch.channels_last)


def load(path: Path) -> nn.Module:
    model = convnext()
    model.load_state_dict(torch.load(path, map_location="cuda"))
    return model


def summarize():
    """Errors per test slide, averaged over the slides of each fold model, then over the four fold models."""
    p = pd.concat([pd.read_csv(f).assign(pixels=f.parts[-4], train=f.parts[-3], fold=f.parts[-2])
                   for f in RUNS.glob("*/*/fold*/preds.csv")])
    p["err"] = (p.pred_um - p.offset_um).abs()
    p["wrong"] = 100 * (np.sign(p.pred_um) != np.sign(p.offset_um))
    keys = ["pixels", "train", "scanner"]
    per_fold = p.groupby(keys + ["fold", "slide_id"])[["err", "wrong"]].mean().groupby(keys + ["fold"]).mean()
    s = per_fold.groupby(keys).agg(mae=("err", "mean"), mae_min=("err", "min"), mae_max=("err", "max"),
                                   wrong_pct=("wrong", "mean"), n_folds=("err", "size"))
    s = s.round(2).reset_index().rename(columns={"scanner": "test"})
    s.to_csv(RUNS / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpp", type=float, help="resample both scanners to this pixel size in um")
    args = ap.parse_args()
    s = samples(pd.read_csv(DATA / labels_name(mpp=args.mpp)))
    test_df = s[s.split == "test"]
    mpp_um = s.groupby("scanner").mpp_um.first()
    runs = RUNS / (f"mpp{args.mpp}" if args.mpp else "native")
    for scanner in SCANNERS:
        resampled = args.mpp is not None and native_px(PATCH, args.mpp, mpp_um[scanner]) != PATCH
        for fold in [1, 2, 3, 4]:
            out = runs / scanner / f"fold{fold}"
            if (out / "preds.csv").exists():
                continue
            weights = out if args.mpp is None or resampled else RUNS / "native" / scanner / f"fold{fold}"
            if (weights / "model.pt").exists():
                out.mkdir(parents=True, exist_ok=True)
                model = load(weights / "model.pt")
            else:
                assert weights == out, f"run train.py without --mpp first: {weights / 'model.pt'} is missing"
                model = train(s, scanner, fold, out, args.mpp)
            test_df.assign(pred_um=predict(model, test_df, args.mpp)).to_csv(out / "preds.csv", index=False)
    summarize()
