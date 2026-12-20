# Fixed-Deadline Landslides

Data, experimental code, results and frozen checkpoints for the fixed-deadline optical landslide mapping study.

- `data/` — event intervals, patch footprints, coverage and spectral inputs.
- `results/` — coverage, detection, Italy and transfer results.
- `evidence/` — experiment scripts, protocols, metrics and 15 frozen model checkpoints.

## Run

Install dependencies with `python -m pip install -r requirements.txt`.
Run `python summarize.py` for key results or `python -m unittest discover -s tests` for the included checks.
Use `python run.py SCRIPT.py --help` to inspect experiment arguments, for example `python run.py reviewer_siamese.py --help`.

Raw Sentinel-2 NetCDF archives are available from [Sen12Landslides, pinned revision](https://huggingface.co/datasets/paulhoehn/Sen12Landslides/tree/311f426d0e2fa9b532772fbee0641e2f9db6da00). Additional scene IDs are in `data/catalogue_scenes.csv`. Some scripts require prepared datasets and CUDA or XPU hardware. Rates are fractions unless marked as percent or percentage points. Original imagery retains its source terms.
