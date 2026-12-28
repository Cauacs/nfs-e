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
- `src/nfse/tools.py`: `LookupTools(df)` binds the 8 v2 NFS-e lookup methods (`get_municipality_info`, `get_municipality_by_ibge`, `search_municipality`, `get_state_statistics`, `get_region_statistics`, `list_municipalities`, `rank_states`, `list_capitals`) to a dataframe; `.registry` exposes callable tools.
- `src/nfse/datasets.py`: deterministic UF split, balanced template-disjoint v2 dataset generation across all 8 tools + hard-negative refusals, and JSONL writing.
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

Staging goes to ignored `build/kaggle-code/`. Only `src/nfse/*.py`, `scripts/train_functiongemma.py`, `pyproject.toml`, `requirements.txt`, and this README enter `nfse-code.zip`. The trainer is also staged as a standalone entry point. A SHA-256 manifest accompanies each snapshot. Models, local data, generated JSONL files, credentials, and virtualenvs are excluded. This snapshot does not introduce a new source-code license.

After a code dataset update, update the input to its latest version in the Kaggle editor if the existing session still uses an older attachment, and restart the session to clear cached imports. Published notebook versions retain their associated inputs. The bootstrap prints which code source it selected.

### Initial LoRA fine-tuning

`scripts/train_functiongemma.py` trains a small LoRA adapter from `train_candidates.jsonl` and selects checkpoints using `validation.jsonl` loss. It follows [Google’s FunctionGemma fine-tuning guide](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma) for the developer/user/assistant conversation and tool schema. Unlike the guide’s full-sequence SFT example, this experiment masks the prompt and trains only on the assistant’s tool-call continuation. Run on Kaggle with GPU enabled:

```bash
python -m pip install -e '.[train]'
CUDA_VISIBLE_DEVICES=0 python scripts/train_functiongemma.py \\
  --model-path "$FUNCTIONGEMMA_MODEL_PATH" \\
  --csv-path "$NFSE_CSV_PATH" \\
  --train train_candidates.jsonl --validation validation.jsonl \\
  --output-dir /kaggle/working/nfse-functiongemma-lora
```

The JSONL files and CSV must be available in the Kaggle working directory or supplied via paths. Set `SMOKE_TEST = True` in the Kaggle notebook (or pass `--smoke-test` to the script) to run one training step and a small validation pass before committing to an epoch. Smoke-test artifacts use a separate output directory in the notebook. This first experiment uses synthetic template examples; validation loss is not a real-world quality score. Evaluate generated tool calls separately, and do not use `baseline_test.jsonl` for training or checkpoint selection.

The notebook defaults to two DistributedDataParallel (DDP) workers when **GPU T4 x2** is selected. Each worker processes its own microbatches and synchronizes gradients instead of gathering full vocabulary logits onto GPU 0. With microbatch size 1, each worker accumulates 8 microbatches, for an effective batch of 16 examples across both GPUs. With `USE_TWO_GPUS = False` or when only one GPU is available, the notebook falls back to one worker with 16 accumulation steps. To launch the two-GPU configuration directly, replace `CUDA_VISIBLE_DEVICES=0 python` in the command above with `python -m torch.distributed.run --standalone --nproc-per-node=2`. On T4 GPUs, training and inference run in FP32 (and BF16 on Ampere+ GPUs) because Gemma 3 / FunctionGemma overflows in FP16. GPU is enabled and internet remains disabled in `kernel-metadata.json`. The notebook defaults to a full 2-epoch training + held-out comparison run (`RUN_FINE_TUNING = True`, `TRAIN_EPOCHS = 2`, `RUN_ADAPTER_EVALUATION = True`, `COMPARE_MATCHED_BASE = True`) and skips the older English-prompt baseline. `push` deliberately uses `--no-run`; after pushing, start the version with Kaggle's Save & Run All so Kaggle persists all outputs in `/kaggle/working/`. If `peft` is absent from the Kaggle image, the run will need a Kaggle environment that already provides it because internet is disabled.

### Saved outputs and adapter evaluation

A full Kaggle Save & Run All persists the trained LoRA adapter and `training_summary.json` under `/kaggle/working/nfse-functiongemma-lora/`, per-example predictions and summaries (`adapter_results.jsonl`, `adapter_summary.json`, `matched_base_results.jsonl`, `matched_base_summary.json`, `adapter_challenge_results.jsonl`, `adapter_challenge_summary.json`, `matched_base_challenge_results.jsonl`, `matched_base_challenge_summary.json`, `comparison_summary.json`, `split.json`) under `/kaggle/working/nfse-functiongemma-evaluation/`, and a single downloadable bundle at `/kaggle/working/nfse-evaluation-results.zip`. Batched inference groups prompts by exact unpadded token length (and disables KV caching if a prompt reaches Gemma 3's sliding window) so mixed-length left-padding cannot corrupt sliding-window attention. To evaluate an existing adapter without retraining, set `RUN_FINE_TUNING = False` and `RUN_ADAPTER_EVALUATION = True` (and point `ADAPTER_PATH` to the saved adapter directory). Evaluation batches `EVAL_BATCH_SIZE` prompts per window on one GPU (default: 32; lower it if GPU memory runs out). Set `COMPARE_MATCHED_BASE = True` to evaluate with the adapter disabled using the same Portuguese prompt, tokenizer, and held-out examples, and `RUN_CHALLENGE_EVALUATION = True` to also score free-form/paraphrased PT-BR and out-of-scope queries on the held-out states.
