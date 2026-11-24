# BIFOCAL

Code for BIFOCAL, the bi-scanner z-stack dataset for single-shot autofocus (regressing the signed focus offset from one
image): data loader, focus labels and baseline. The dataset itself (20 slides, each scanned as 40× z-stacks on a
Hamamatsu NanoZoomer S60v2 and an Olympus VS200), its files, labels and split are described in its README.
The dataset is at [10.5281/zenodo.24499370](https://doi.org/10.5281/zenodo.24499370), the code at https://github.com/NiklasHargarter/bifocal.

## Code

```
uv sync
export BIFOCAL_DATA=/path/to/data    # absolute path of the folder with fields.csv (default ./data)
uv run python dataset.py             # optional: uncompressed cache for faster training (about 2× the release)
uv run python train.py               # baseline at native pixel size
uv run python labels.py --mpp 0.23   # labels with both scanners resampled to 0.23 µm
uv run python train.py --mpp 0.23    # baseline at 0.23 µm
```

```python
from dataset import Patches, samples

df = samples()                                   # one row per patch and plane, with offset_um and split
ds = Patches(df[df.scanner == "olympus-vs200"])  # (uint8 3 × 224 × 224 tensor, offset_um)
```

- `dataset.py`: `samples()`, the `Patches` dataset and `normalize()`. For other labels, pass them to `samples()` and
  the matching `patch` or `mpp` to `Patches`, e.g. `Patches(samples(pd.read_csv(DATA / "labels_mpp0.23.csv")), mpp=0.23)`.
- `labels.py`: regenerates `labels.csv`; `--patch` and `--mpp` write labels for other patch sizes or a common pixel size.
- `train.py`: the baseline, a ConvNeXt-Tiny trained once per scanner and fold on all patches and tested on the test
  slides of both scanners; weights are saved as `runs/<pixels>/<scanner>/fold<k>/model.pt`. At 0.23 µm only the
  Olympus models are retrained, since the Hamamatsu patches are not resampled. Results are in `runs/summary.csv` and
  in the dataset README.

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0.

## Citation

Please cite the paper and the dataset:

```bibtex
@inproceedings{hargarter2027bifocal,
  title     = {A Bi-scanner Autofocus Dataset of Identical Histologic Sections across Tissues and Stains},
  author    = {Hargarter, Niklas and Weiss, Viktoria and Porsche, Nils and Banerjee, Sweta and Neumann, Annina and Bertram, Christof A. and Aubreville, Marc},
  booktitle = {Bildverarbeitung f{\"u}r die Medizin 2027},
  publisher = {Springer Vieweg},
  year      = {2027}
}

@dataset{hargarter2026bifocaldata,
  title     = {BIFOCAL: Bi-Scanner Focus Dataset},
  author    = {Hargarter, Niklas and Weiss, Viktoria and Porsche, Nils and Banerjee, Sweta and Neumann, Annina and Bertram, Christof A. and Aubreville, Marc},
  publisher = {Zenodo},
  version   = {1.0},
  year      = {2026},
  doi       = {10.5281/zenodo.24499370}
}
```
