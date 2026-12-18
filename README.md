# NFS-e FunctionGemma experiments

Local Jupyter exploration with reusable, testable Python modules. The notebook currently evaluates the base model; it does not fine-tune it.

## Setup

From the repository root, using the same environment as the Jupyter kernel:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -v
```

Alternatively, `python -m pip install -e '.[model]'` installs the package and model dependencies together. Lookup, parser, dataset, and scoring tests need only the base package (`pip install -e .`).

Open `nfs-e-gemmafunction-finetunning.ipynb` with the repository root as its working directory. If the running kernel uses another environment, run `%pip install -e .` in that kernel. Reload the notebook after external edits, then restart the kernel and Run All. Saved outputs were cleared during extraction to avoid displaying stale results.

For local module edits, optionally run `%load_ext autoreload` and `%autoreload 2` in a separate cell. Autoreload is intentionally disabled by default because Kaggle's bundled extension can be incompatible with its Python version. Re-run the relevant construction cells after changing data, schemas, or model configuration. Autoreload is not a substitute for a clean-kernel run.

## Run locally in Jupyter

From the repository root, activate the environment so notebook kernels use its Python:

```bash
source .venv/bin/activate
jupyter lab nfs-e-gemmafunction-finetunning.ipynb
```

In Jupyter, select **Kernel → Restart Kernel and Run All Cells** for a clean full run. The full evaluation runs 6,727 examples and can be slow on CPU.

To execute headlessly in a fresh kernel without overwriting the source notebook:

```bash
source .venv/bin/activate
mkdir -p runs/local-baseline
jupyter nbconvert --execute --to notebook \
  --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=python3 \
  --output baseline-executed.ipynb \
  --output-dir runs/local-baseline \
  nfs-e-gemmafunction-finetunning.ipynb
```

The executed notebook is saved under `runs/local-baseline/`; JSON/JSONL artifacts are written in the source notebook's directory (the repository root). These generated files are ignored by Git. Timeout `-1` allows long-running cells; execution still stops on errors.

## Modules

- `src/nfse/resources.py`: resource paths and CSV loading.
- `src/nfse/tools.py`: `LookupTools(df)` binds the three lookup methods to a dataframe; `.registry` exposes callable tools.
- `src/nfse/datasets.py`: deterministic UF split, template examples, and JSONL writing.
- `src/nfse/parsing.py`: FunctionGemma call parser, without model dependencies.
- `src/nfse/inference.py`: explicit model loading and deterministic generation.
- `src/nfse/evaluation.py`: scoring via an injected generation function and tool registry, plus summaries.

No data, model, or files are loaded/written simply by importing modules. Dataset generation and evaluation return values; the notebook explicitly saves artifacts.

## Resources and evaluation

See `resources/README.md` for local resources. Path resolution uses `NFSE_CSV_PATH` / `FUNCTIONGEMMA_MODEL_PATH` overrides, then local `resources/`, then the existing Kaggle mounts. Relative paths are resolved from the working directory.

The held-out split and example order are unchanged from the original notebook. Do not train or tune on `baseline_test.jsonl`; use a separate validation split for experimentation. Executability means the generated call ran, not that it answered the question correctly.

## Kaggle

The private dataset `causene/nfse-code` contains a code-only snapshot and is attached via `kernel-metadata.json`. The notebook bootstrap loads local `src/` or the attached code, supporting both Kaggle mount layouts and either extracted or intact ZIP archives. No package installation or internet is needed for the code itself; model dependencies must already be installed.

Use the Kaggle CLI in the same Python environment (`python -m pip install kaggle` if needed), authenticated with your own Kaggle credentials. Never put credentials in the repository.

```bash
# Inspect the allowlisted upload before publishing (no network):
python scripts/kaggle_publish.py prepare

# First publication only; defaults to PRIVATE:
python scripts/kaggle_publish.py create

# Later changes:
python scripts/kaggle_publish.py version --message "Describe the change"

# Wait until the dataset version is ready:
python -m kaggle datasets status causene/nfse-code

# Save the notebook and attachments on Kaggle WITHOUT running it:
python scripts/kaggle_publish.py push
```

Staging goes to ignored `build/kaggle-code/`. Only `src/nfse/*.py`, `pyproject.toml`, `requirements.txt`, and this README enter `nfse-code.zip`. A SHA-256 manifest accompanies each snapshot. Models, local data, generated JSONL files, credentials, and virtualenvs are excluded. This snapshot does not introduce a new source-code license.

After a code dataset update, update the input to its latest version in the Kaggle editor if the existing session still uses an older attachment, and restart the session to clear cached imports. Published notebook versions retain their associated inputs. The bootstrap prints which code source it selected.

GPU and internet remain disabled in `kernel-metadata.json`. Enable an appropriate accelerator before full evaluation/training. `push` deliberately uses `--no-run` to avoid accidentally starting the full held-out evaluation. To run manually after checking settings, use Kaggle's Run All/Save Version, or `python -m kaggle kernels push -p .`.
