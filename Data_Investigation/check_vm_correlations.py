
from pathlib import Path
from itertools import combinations

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_ROOT / "Data" / "fastStorage" / "2013-8"
SELECTED_FILE = PROJECT_ROOT / "data" / "selected_vms.csv"
OUTPUT_FOLDER = PROJECT_ROOT / "data"

# Settings
CORRELATION_THRESHOLD = 0.90
MIN_OVERLAP_RECORDS = 100


def load_selected_vm_ids():
    selected = pd.read_csv(SELECTED_FILE)

    # Handle common column-name variations.
    column_lookup = {
        column.strip().lower().replace(" ", "").replace("_", ""): column
        for column in selected.columns
    }

    vm_column = None

    for candidate in ["vmid", "id", "vm"]:
        if candidate in column_lookup:
            vm_column = column_lookup[candidate]
            break

    if vm_column is None:
        raise ValueError(
            f"Could not identify the VM ID column. "
            f"Available columns: {list(selected.columns)}"
        )

    return selected[vm_column].dropna().astype(int).tolist()


def load_vm_timeseries(vm_id):
    file_path = DATA_FOLDER / f"{vm_id}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing VM file: {file_path}")

    df = pd.read_csv(
        file_path,
        sep=r";\s*",
        engine="python"
    )

    df.columns = df.columns.str.strip()

    timestamp_column = "Timestamp [ms]"
    cpu_column = "CPU usage [%]"

    if timestamp_column not in df.columns:
        raise ValueError(
            f"Timestamp column not found in VM {vm_id}: "
            f"{list(df.columns)}"
        )

    if cpu_column not in df.columns:
        raise ValueError(
            f"CPU column not found in VM {vm_id}: "
            f"{list(df.columns)}"
        )

    df[timestamp_column] = pd.to_numeric(
        df[timestamp_column], errors="coerce"
    )

    df[cpu_column] = pd.to_numeric(
        df[cpu_column], errors="coerce"
    )

    df = df[[timestamp_column, cpu_column]].dropna()

    if df[timestamp_column].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in VM {vm_id}."
        )

    df = df.rename(columns={
        timestamp_column: "timestamp",
        cpu_column: f"VM_{vm_id}"
    })

    return df


def main():
    vm_ids = load_selected_vm_ids()

    print(f"Selected VMs: {len(vm_ids)}")
    print("Loading CPU time series...")

    vm_data = {}

    for vm_id in vm_ids:
        vm_data[vm_id] = load_vm_timeseries(vm_id)
        print(
            f"VM {vm_id}: "
            f"{len(vm_data[vm_id])} records loaded"
        )

    correlation_matrix = pd.DataFrame(
        index=vm_ids,
        columns=vm_ids,
        dtype=float
    )

    overlap_matrix = pd.DataFrame(
        index=vm_ids,
        columns=vm_ids,
        dtype=float
    )

    pair_results = []

    for vm_id in vm_ids:
        correlation_matrix.loc[vm_id, vm_id] = 1.0
        overlap_matrix.loc[vm_id, vm_id] = 1.0

    print("\nComparing VM pairs...")

    for vm_a, vm_b in combinations(vm_ids, 2):

        merged = pd.merge(
            vm_data[vm_a],
            vm_data[vm_b],
            on="timestamp",
            how="inner"
        )

        overlap_count = len(merged)

        smaller_series_size = min(
            len(vm_data[vm_a]),
            len(vm_data[vm_b])
        )

        overlap_ratio = (
            overlap_count / smaller_series_size
            if smaller_series_size > 0 else 0
        )

        correlation = None

        if overlap_count >= MIN_OVERLAP_RECORDS:
            correlation = merged[
                [f"VM_{vm_a}", f"VM_{vm_b}"]
            ].corr().iloc[0, 1]

            if pd.notna(correlation):
                correlation = float(correlation)
            else:
                correlation = None

        correlation_matrix.loc[vm_a, vm_b] = correlation
        correlation_matrix.loc[vm_b, vm_a] = correlation

        overlap_matrix.loc[vm_a, vm_b] = overlap_ratio
        overlap_matrix.loc[vm_b, vm_a] = overlap_ratio

        flagged = (
            correlation is not None
            and abs(correlation) >= CORRELATION_THRESHOLD
        )

        pair_results.append({
            "VM_A": vm_a,
            "VM_B": vm_b,
            "Common_Records": overlap_count,
            "Overlap_Percentage": round(overlap_ratio * 100, 2),
            "Pearson_Correlation": correlation,
            "Highly_Correlated": flagged
        })

    pairs_df = pd.DataFrame(pair_results)

    pairs_df = pairs_df.sort_values(
        by="Pearson_Correlation",
        key=lambda values: values.abs(),
        ascending=False,
        na_position="last"
    )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    correlation_matrix.to_csv(
        OUTPUT_FOLDER / "selected_vm_correlations.csv"
    )

    overlap_matrix.to_csv(
        OUTPUT_FOLDER / "selected_vm_overlap.csv"
    )

    pairs_df.to_csv(
        OUTPUT_FOLDER / "selected_vm_correlation_pairs.csv",
        index=False
    )

    print("\n========== HIGH CORRELATION PAIRS ==========")

    flagged_pairs = pairs_df[
        pairs_df["Highly_Correlated"] == True
    ]

    if flagged_pairs.empty:
        print("No pairs exceeded the correlation threshold.")
    else:
        print(
            flagged_pairs[
                [
                    "VM_A",
                    "VM_B",
                    "Common_Records",
                    "Overlap_Percentage",
                    "Pearson_Correlation"
                ]
            ].to_string(index=False)
        )

    print("\n========== LOW OVERLAP PAIRS ==========")

    low_overlap = pairs_df[
        pairs_df["Overlap_Percentage"] < 80
    ]

    if low_overlap.empty:
        print("All pairs have at least 80% timestamp overlap.")
    else:
        print(
            low_overlap[
                [
                    "VM_A",
                    "VM_B",
                    "Common_Records",
                    "Overlap_Percentage"
                ]
            ].to_string(index=False)
        )

    print("\n========== OUTPUT FILES ==========")
    print("data/selected_vm_correlations.csv")
    print("data/selected_vm_overlap.csv")
    print("data/selected_vm_correlation_pairs.csv")

    print("\nCorrelation analysis completed.")


if __name__ == "__main__":
    main()
