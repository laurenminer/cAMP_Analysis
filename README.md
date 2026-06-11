# cAMP_Analysis

Tests whether neural ensemble activity tracks roam/dwell behavioral state in
whole-brain *C. elegans* imaging, including a time-lag analysis (does neural
activity lead the behavioral transition?).

## Run

```bash
uv run python run_alignment.py
```

Or step through `# %%` cells in VS Code's interactive window.

Outputs land in `cAMP_Analysis/<DATASET_CODE>/` (12 figures + a summary CSV).

## Files

- `alignment_utils.py` — helpers: data loading, neuron clustering, behavioral
  HMM (fixed + refit, with posteriors), lagged cross-correlation / MI / kappa,
  peri-transition averages, neural HMM, circular-shift null.
- `run_alignment.py` — driver, one dataset at a time. Change `DATASET_CODE`
  to switch animals.

## Hypothesis recap

- Visually, neural activity in this dataset separates into ~3 ensembles
  whose time-courses look chunked.
- Behavioral roam/dwell is inferred from `(|velocity|, |angular velocity|)`
  via a categorical HMM (existing pipeline).
- Question: do the neural ensembles predict the behavioral state, and do
  they *lead* it in time?

## Future work

- SLDS / switching-dynamical-system alternative (via the `ssm` library) when
  the HMM proves insufficient.
- Multi-dataset loop across all `*_output` folders.
