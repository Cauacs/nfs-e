"""Resolve local resources, with environment overrides and Kaggle fallbacks."""

import os
from pathlib import Path

import pandas as pd

CSV_FILENAME = "nfse_emissor_nacional_municipios_2026-11-20.csv"
KAGGLE_CSV_PATH = Path(
    "/kaggle/input/datasets/erppro/nfs-e-emissor-nacional-nos-5-570-municpios"
) / CSV_FILENAME
KAGGLE_MODEL_PATH = Path(
    "/kaggle/input/models/google/functiongemma/transformers/functiongemma-270m-it/1"
)


def resolve_paths(resource_dir: str | Path = "resources") -> tuple[Path, Path]:
    """Return CSV and model paths; explicit environment overrides take precedence."""
    resource_dir = Path(resource_dir)
    csv = resource_dir / CSV_FILENAME
    model = resource_dir / "functiongemma-270m-it"
    csv_path = (
        Path(os.environ["NFSE_CSV_PATH"]).expanduser()
        if os.environ.get("NFSE_CSV_PATH")
        else next((p for p in (csv, KAGGLE_CSV_PATH) if p.is_file()), csv)
    )
    model_path = (
        Path(os.environ["FUNCTIONGEMMA_MODEL_PATH"]).expanduser()
        if os.environ.get("FUNCTIONGEMMA_MODEL_PATH")
        else next((p for p in (model, KAGGLE_MODEL_PATH) if p.is_dir()), model)
    )
    return csv_path, model_path


def load_data(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found at {csv_path}. Set NFSE_CSV_PATH to the local CSV."
        )
    return pd.read_csv(csv_path)
