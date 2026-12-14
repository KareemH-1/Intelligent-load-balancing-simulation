
import os
import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SELECTION_FILE = os.path.join(
    PROJECT_ROOT, "data", "selected_vms.csv"
)

VM_DATA_FOLDER = os.path.join(
    PROJECT_ROOT, "Data", "fastStorage", "2013-8"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT, "data", "vm_resource_audit.csv"
)



TIMESTAMP = "Timestamp [ms]"

RESOURCE_COLUMNS = [
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]"
]

THROUGHPUT_COLUMNS = [
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]"
]



def get_vm_ids():
    selection = pd.read_csv(SELECTION_FILE)

    possible_columns = ["VM_ID", "vm_id", "VM", "vm", "ID", "id"]

    for column in possible_columns:
        if column in selection.columns:
            return selection[column].dropna().astype(int).tolist()

    raise ValueError(
        "Could not find the VM ID column in selected_vms.csv. "
        f"Available columns: {list(selection.columns)}"
    )


def load_vm(vm_id):
    file_path = os.path.join(VM_DATA_FOLDER, f"{vm_id}.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    df = pd.read_csv(
        file_path,
        sep=r";\s*",
        engine="python"
    )

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def percentage(condition, total):
    if total == 0:
        return 0.0

    return condition.sum() / total * 100


def add_resource_statistics(result, df, column):
    values = df[column].dropna()

    prefix = column.replace(" ", "_").replace("/", "_")

    if len(values) == 0:
        return

    result[f"{prefix}_zero_pct"] = percentage(values == 0, len(values))
    result[f"{prefix}_negative_pct"] = percentage(values < 0, len(values))
    result[f"{prefix}_unique"] = values.nunique()
    result[f"{prefix}_constant"] = values.nunique() <= 1

    result[f"{prefix}_min"] = values.min()
    result[f"{prefix}_mean"] = values.mean()
    result[f"{prefix}_median"] = values.median()
    result[f"{prefix}_p95"] = values.quantile(0.95)
    result[f"{prefix}_p99"] = values.quantile(0.99)
    result[f"{prefix}_max"] = values.max()
    result[f"{prefix}_std"] = values.std()


def audit_vm(vm_id):

    df = load_vm(vm_id)

    result = {
        "VM_ID": vm_id,
        "records": len(df),
        "missing_numeric_values": int(df.isna().sum().sum()),
        "duplicate_timestamps": 0,
        "timestamp_interval_median_seconds": None,
        "timestamp_interval_min_seconds": None,
        "timestamp_interval_max_seconds": None,
        "timestamp_interval_consistent": False
    }

    if TIMESTAMP not in df.columns:
        raise ValueError(f"Timestamp column missing in VM {vm_id}")

    timestamps = df[TIMESTAMP].dropna()

    result["duplicate_timestamps"] = int(timestamps.duplicated().sum())

    # Detect seconds vs milliseconds.
    if len(timestamps) > 0 and timestamps.median() > 100_000_000_000:
        timestamp_scale = 1000
    else:
        timestamp_scale = 1

    intervals = timestamps.sort_values().diff().dropna() / timestamp_scale

    if len(intervals) > 0:
        result["timestamp_interval_median_seconds"] = intervals.median()
        result["timestamp_interval_min_seconds"] = intervals.min()
        result["timestamp_interval_max_seconds"] = intervals.max()

        result["timestamp_interval_consistent"] = (
            intervals.nunique() == 1
        )

    # Resource statistics.
    for column in RESOURCE_COLUMNS:

        if column not in df.columns:
            print(f"WARNING: Missing column '{column}' in VM {vm_id}")
            continue

        add_resource_statistics(result, df, column)

    # CPU cores and CPU capacity.
    for column in [
        "CPU cores",
        "CPU capacity provisioned [MHZ]"
    ]:
        if column in df.columns:
            values = df[column].dropna()

            result[f"{column}_unique"] = values.nunique()
            result[f"{column}_constant"] = values.nunique() <= 1
            result[f"{column}_min"] = values.min()
            result[f"{column}_max"] = values.max()

    # Memory checks.
    memory_capacity = df["Memory capacity provisioned [KB]"]
    memory_usage = df["Memory usage [KB]"]

    result["zero_memory_capacity_records"] = int(
        (memory_capacity == 0).sum()
    )

    result["zero_memory_usage_records"] = int(
        (memory_usage == 0).sum()
    )

    result["memory_usage_above_capacity_records"] = int(
        (memory_usage > memory_capacity).sum()
    )

    # CPU utilization checks.
    cpu = df["CPU usage [%]"]

    result["cpu_above_100_records"] = int((cpu > 100).sum())
    result["cpu_below_0_records"] = int((cpu < 0).sum())

    return result


def main():

    print("=" * 60)
    print("VM RESOURCE DATA AUDIT")
    print("=" * 60)

    vm_ids = get_vm_ids()

    print(f"VMs to audit: {len(vm_ids)}")

    results = []

    for index, vm_id in enumerate(vm_ids, start=1):

        print(f"[{index}/{len(vm_ids)}] Auditing VM {vm_id}...")

        try:
            result = audit_vm(vm_id)
            results.append(result)

        except Exception as error:
            print(f"ERROR auditing VM {vm_id}: {error}")

    if not results:
        print("No VMs were successfully audited.")
        return

    audit_df = pd.DataFrame(results)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    audit_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)

    print(f"Successfully audited VMs: {len(results)}")

    print(
        "Total records:",
        audit_df["records"].sum()
    )

    print(
        "Total missing numeric values:",
        audit_df["missing_numeric_values"].sum()
    )

    print(
        "Total duplicate timestamps:",
        audit_df["duplicate_timestamps"].sum()
    )

    print(
        "Total zero memory capacity records:",
        audit_df["zero_memory_capacity_records"].sum()
    )

    print(
        "Total memory usage above capacity:",
        audit_df["memory_usage_above_capacity_records"].sum()
    )

    print(
        "Total CPU observations above 100%:",
        audit_df["cpu_above_100_records"].sum()
    )

    print("\nTimestamp interval consistency:")
    print(
        audit_df[
            ["VM_ID", "timestamp_interval_median_seconds",
             "timestamp_interval_consistent"]
        ].to_string(index=False)
    )

    print("\nDetailed results saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
