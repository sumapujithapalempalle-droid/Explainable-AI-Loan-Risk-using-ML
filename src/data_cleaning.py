
"""Stage 1: Load, map, analyze and integrate loan datasets."""

import pandas as pd

from config import BUNDLED_DATASET
from src.column_mapper import build_mapping_table, map_columns
from src.dataset_analyzer import analyze_dataset
from src.dataset_integrator import integrate_datasets
from src.synthetic_generator import SyntheticGenerator


def clean_and_integrate_data():
    print("1. Loading and mapping dataset...")

    raw = pd.read_csv(BUNDLED_DATASET)

    mapping = build_mapping_table(raw)
    mapped = map_columns(raw, mapping)["dataframe"]

    analysis = analyze_dataset(mapped, BUNDLED_DATASET.name)

    print("2. Generating synthetic records...")

    generated = SyntheticGenerator(seed=42).generate(
        mapped,
        n_records=2500,
        loan_type="Both",
        include_missing_features=True,
        balance_classes=True,
    )

    print("3. Integrating datasets...")

    integration = integrate_datasets(
        raw,
        mapped,
        generated["dataframe"],
        generated["report"],
        include_synthetic=True,
    )

    combined = integration["combined"]

    print(f"Combined records: {len(combined)}")

    return {
        "raw": raw,
        "mapped": mapped,
        "analysis": analysis,
        "generated": generated,
        "integration": integration,
        "combined": combined,
    }


if __name__ == "__main__":
    result = clean_and_integrate_data()
    print("Data cleaning and integration completed.")
