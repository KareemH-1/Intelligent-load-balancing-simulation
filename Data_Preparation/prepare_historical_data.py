
import os
import numpy as np
import pandas as pd


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SELECTION_FILE = os.path.join(
    PROJECT_ROOT, "data", "selected_vms.csv"
)

VM_DATA_FOLDER = os.path.join(
    PROJECT_ROOT, "Data", "fastStorage", "2013-8"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT, "data", "historical_server_resources.csv"
)


SAMPLING_INTERVAL_SECONDS = 300
MAX_OBSERVATION_AGE_SECONDS = 300

TIMESTAMP_COLUMN = "Timestamp [ms]"

SOURCE_COLUMNS = {
    "CPU cores": "cpu_cores",
    "CPU capacity provisioned [MHZ]": "cpu_capacity_mhz",
    "CPU usage [MHZ]": "cpu_usage_mhz",
    "CPU usage [%]": "cpu_usage_pct",
    "Memory capacity provisioned [KB]": "memory_capacity_kb",
    "Memory usage [KB]": "memory_usage_kb",
    "Disk read throughput [KB/s]": "disk_read_kb_s",
    "Disk write throughput [KB/s]": "disk_write_kb_s",
    "Network received throughput [KB/s]": "network_rx_kb_s",
    "Network transmitted throughput [KB/s]": "network_tx_kb_s"
}


def get_vm_ids():

    selection = pd.read_csv(SELECTION_FILE)

    possible_columns = [
        "VM_ID", "vm_id", "VM", "vm", "ID", "id"
    ]

    for column in possible_columns:

        if column in selection.columns:

            return (
                selection[column]
                .dropna()
                .astype(int)
                .tolist()
            )

    raise ValueError(
        "VM ID column not found in selected_vms.csv. "
        f"Available columns: {list(selection.columns)}"
    )


def load_vm(vm_id):

    file_path = os.path.join(
        VM_DATA_FOLDER,
        f"{vm_id}.csv"
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    df = pd.read_csv(
        file_path,
        sep=r";\s*",
        engine="python"
    )

    df.columns = df.columns.str.strip()

    required_columns = [
        TIMESTAMP_COLUMN,
        *SOURCE_COLUMNS.keys()
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"VM {vm_id} is missing columns: {missing_columns}"
        )

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"VM {vm_id} contains missing or invalid values."
        )

    if df[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError(
            f"VM {vm_id} contains duplicate timestamps."
        )

    return df


def convert_timestamps(df):

    timestamps = df[TIMESTAMP_COLUMN]

    if timestamps.median() > 100_000_000_000:
        return timestamps / 1000

    return timestamps


def main():

    print("=" * 60)
    print("HISTORICAL RESOURCE DATA PREPARATION")
    print("=" * 60)

    vm_ids = get_vm_ids()

    if len(vm_ids) != len(set(vm_ids)):
        raise ValueError("Duplicate VM IDs found in selection.")

    print(f"Selected VMs: {len(vm_ids)}")

    vm_data = {}

    for index, vm_id in enumerate(vm_ids, start=1):

        print(f"[{index}/{len(vm_ids)}] Loading VM {vm_id}...")

        df = load_vm(vm_id)

        df["_timestamp_seconds"] = convert_timestamps(df)

        vm_data[vm_id] = df
        
    all_timestamps = np.concatenate([
        df["_timestamp_seconds"].to_numpy()
        for df in vm_data.values()
    ])

    earliest_timestamp = all_timestamps.min()
    latest_timestamp = all_timestamps.max()

    timeline_start = (
        np.ceil(
            earliest_timestamp / SAMPLING_INTERVAL_SECONDS
        ) * SAMPLING_INTERVAL_SECONDS
    )

    timeline_end = (
        np.floor(
            latest_timestamp / SAMPLING_INTERVAL_SECONDS
        ) * SAMPLING_INTERVAL_SECONDS
    )

    timeline_timestamps = np.arange(
        timeline_start,
        timeline_end + 1,
        SAMPLING_INTERVAL_SECONDS
    )

    total_slots = len(timeline_timestamps)

    print("\nCommon timeline:")
    print(f"Start timestamp: {timeline_start:.0f}")
    print(f"End timestamp:   {timeline_end:.0f}")
    print(f"Five-minute slots: {total_slots:,}")


    aligned_vms = []

    for index, vm_id in enumerate(vm_ids, start=1):

        print(f"[{index}/{len(vm_ids)}] Aligning VM {vm_id}...")

        df = vm_data[vm_id].copy()

        source = df[
            list(SOURCE_COLUMNS.keys())
        ].copy()

        source["source_timestamp_seconds"] = (
            df["_timestamp_seconds"].astype("float64").to_numpy()
        )

        source = source.sort_values(
            "source_timestamp_seconds"
        ).reset_index(drop=True)

        target = pd.DataFrame({
            "timestamp_seconds": timeline_timestamps.astype("float64")
        })

        aligned = pd.merge_asof(
            target,
            source,
            left_on="timestamp_seconds",
            right_on="source_timestamp_seconds",
            direction="backward",
            tolerance=300
        )

        aligned["VM_ID"] = vm_id

        aligned["observation_age_seconds"] = (
            aligned["timestamp_seconds"]
            - aligned["source_timestamp_seconds"]
        )

        aligned["observation_available"] = (
            aligned["source_timestamp_seconds"].notna()
        )

        aligned["is_exact_observation"] = (
            aligned["observation_age_seconds"] == 0
        )

        # Rename original resource columns.
        aligned = aligned.rename(
            columns=SOURCE_COLUMNS
        )

        # Calculate memory utilization.
        aligned["memory_usage_pct"] = (
            aligned["memory_usage_kb"]
            / aligned["memory_capacity_kb"]
            * 100
        )

        aligned.loc[
            aligned["memory_capacity_kb"] <= 0,
            "memory_usage_pct"
        ] = np.nan

        available_count = int(
            aligned["observation_available"].sum()
        )

        exact_count = int(
            aligned["is_exact_observation"].sum()
        )

        missing_count = total_slots - available_count

        print(
            f"    Available states: {available_count:,} | "
            f"Exact observations: {exact_count:,} | "
            f"Unavailable slots: {missing_count:,}"
        )

        aligned_vms.append(aligned)

    # Combine all VMs into one dataset.

    final_df = pd.concat(
        aligned_vms,
        ignore_index=True
    )

    final_df = final_df.sort_values(
        ["timestamp_seconds", "VM_ID"]
    ).reset_index(drop=True)


    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    expected_rows = len(vm_ids) * total_slots

    available_rows = int(
        final_df["observation_available"].sum()
    )

    exact_rows = int(
        final_df["is_exact_observation"].sum()
    )

    missing_rows = expected_rows - available_rows

    print("\n" + "=" * 60)
    print("PREPARATION COMPLETED")
    print("=" * 60)

    print(f"VMs: {len(vm_ids)}")
    print(f"Timeline slots: {total_slots:,}")
    print(f"Expected rows: {expected_rows:,}")
    print(f"Exact historical observations: {exact_rows:,}")
    print(f"Available server states: {available_rows:,}")
    print(f"Missing observations: {missing_rows:,}")

    print(
        f"Observation coverage: "
        f"{available_rows / expected_rows * 100:.2f}%"
    )

    print("\nOutput:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
