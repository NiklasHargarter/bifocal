"""Per-patch focus labels from the released OME-TIFF fields (regenerates labels.csv).

Each field is tiled into square patches, and the Brenner gradient of every patch is computed on every plane. The best
focus is the vertex of a parabola through the maximum and its two neighbouring planes. A patch is flagged `edge` if
the maximum lies on the first or last plane (best_z_um is then that plane), and `flat` if the maximum is less than
1.1 times the median of its curve.

    python labels.py                # labels.csv, 224 px patches at native resolution
    python labels.py --patch 384    # labels_384.csv
    python labels.py --mpp 0.23     # labels_mpp0.23.csv, both scanners resampled to 0.23 um/px
"""

import argparse
import xml.etree.ElementTree as ET
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import tifffile

from dataset import DATA, PATCH

PEAK_MIN = 1.1
OME = {"o": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}


def brenner(plane: np.ndarray, patch: int) -> np.ndarray:
    """Brenner gradient of every patch x patch tile of a square RGB image, as a (rows, cols) array."""
    n = plane.shape[0] // patch
    g = cv2.cvtColor(plane[:n * patch, :n * patch], cv2.COLOR_RGB2GRAY).astype(np.float32)
    t = g.reshape(n, patch, n, patch)
    return ((t[:, 2:] - t[:, :-2]) ** 2).mean(axis=(1, 3))


def peak(b: np.ndarray) -> float:
    """Fractional plane index of the maximum of b."""
    i = int(np.argmax(b))
    if i == 0 or i == len(b) - 1:
        return float(i)
    left, mid, right = b[i - 1], b[i], b[i + 1]
    d = left - 2 * mid + right
    return float(i) if d == 0 else i + 0.5 * (left - right) / d


def fit(curves: np.ndarray, zs: np.ndarray) -> dict:
    ratio = curves.max(1) / np.median(curves, 1)
    i = curves.argmax(1)
    return {
        "peak_ratio": ratio.round(4),
        "flat": ratio < PEAK_MIN,
        "edge": (i == 0) | (i == len(zs) - 1),
        "best_z_um": [round(float(np.interp(peak(c), np.arange(len(zs)), zs)), 4) for c in curves],
    }


def plane_z(tif: tifffile.TiffFile) -> np.ndarray:
    planes = ET.fromstring(tif.ome_metadata).findall(".//o:Plane", OME)
    return np.array([float(p.get("PositionZ")) for p in sorted(planes, key=lambda p: int(p.get("TheZ")))])


def labels_name(patch: int = PATCH, mpp: float | None = None) -> str:
    return "labels" + (f"_{patch}" if patch != PATCH else "") + (f"_mpp{mpp}" if mpp else "") + ".csv"


def native_px(patch: int, mpp: float | None, native_mpp: float) -> int:
    return patch if mpp is None else round(patch * mpp / native_mpp)


def label_field(row: dict, patch: int = PATCH, mpp: float | None = None) -> pd.DataFrame:
    with tifffile.TiffFile(DATA / row["file"]) as tif:
        stack, zs = tif.asarray(), plane_z(tif)
    c = native_px(patch, mpp, row["mpp_um"])
    n = stack.shape[1] // c
    # Resampling the whole n*c block equals resampling each patch, since patch borders fall on output pixel borders.
    planes = [p[:n * c, :n * c] for p in stack]
    if c != patch:
        planes = [cv2.resize(p, (n * patch, n * patch), interpolation=cv2.INTER_AREA) for p in planes]
    curves = np.stack([brenner(p, patch) for p in planes], axis=-1).reshape(n * n, len(zs))
    rows, cols = np.divmod(np.arange(n * n), n)
    df = pd.DataFrame({
        "field_id": row["field_id"], "slide_id": row["slide_id"], "tissue": row["tissue"], "stain": row["stain"],
        "scanner": row["scanner"], "patch_row": rows, "patch_col": cols, "x0_px": cols * c, "y0_px": rows * c,
        "x_um": np.round((cols + 0.5) * c * row["mpp_um"], 2), "y_um": np.round((rows + 0.5) * c * row["mpp_um"], 2),
        **fit(curves, zs),
    })
    brenner_cols = pd.DataFrame(curves.round(3), columns=[f"brenner_{i:02d}" for i in range(len(zs))])
    return pd.concat([df, brenner_cols], axis=1)


def test():
    assert native_px(224, 0.23, 0.136908) == 376
    assert brenner(np.zeros((1344, 1344, 3), np.uint8), 256).shape == (5, 5)
    assert abs(peak(-(np.arange(9.0) - 4.3) ** 2) - 4.3) < 1e-9
    assert peak(np.array([3, 2, 1.0])) == 0
    flat, sharp, edge = np.ones(19), np.ones(19), np.arange(19.0)
    flat[9], sharp[9] = 1.05, 2.0
    lab = fit(np.stack([flat, sharp, edge]), np.arange(19.0))
    assert list(lab["flat"]) == [True, False, False] and list(lab["edge"]) == [False, False, True]
    assert lab["best_z_um"] == [9.0, 9.0, 18.0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=PATCH, help="patch edge in px")
    ap.add_argument("--mpp", type=float, help="resample both scanners to this pixel size in um")
    args = ap.parse_args()
    test()
    fields = pd.read_csv(DATA / "fields.csv")
    with Pool(6) as pool:
        df = pd.concat(pool.imap_unordered(partial(label_field, patch=args.patch, mpp=args.mpp),
                                           fields.to_dict("records")))
    df = df.sort_values(["field_id", "scanner", "patch_row", "patch_col"])
    out = DATA / labels_name(args.patch, args.mpp)
    df.to_csv(out, index=False)
    print(f"{out}: {len(df)} patches, edge {df.edge.groupby(df.scanner).sum().to_dict()}, "
          f"flat {df.flat.groupby(df.scanner).sum().to_dict()}")
