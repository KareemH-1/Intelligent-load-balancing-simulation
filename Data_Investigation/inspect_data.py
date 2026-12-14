
from pathlib import Path
import argparse
import pandas as pd


EXPECTED_COLUMNS = [
    "Timestamp [ms]",
    "CPU cores",
    "CPU capacity provisioned [MHZ]",
    "CPU usage [MHZ]",
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]",
]

NUMERIC_COLUMNS = EXPECTED_COLUMNS


def percentile(series, value):
    clean = series.dropna()

    if len(clean) == 0:
        return None

    return clean.quantile(value)


def inspect_vm(file_path):
    try:
        df = pd.read_csv(
            file_path,
            sep=r";\s*",
            engine="python"
        )

        df.columns = df.columns.str.strip()

        missing_columns = [
            column for column in EXPECTED_COLUMNS
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        for column in NUMERIC_COLUMNS:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        timestamp = df["Timestamp [ms]"]
        cpu_cores = df["CPU cores"]
        cpu_capacity = df["CPU capacity provisioned [MHZ]"]
        memory_capacity = df["Memory capacity provisioned [KB]"]

        cpu_usage = df["CPU usage [%]"]

        valid_memory_capacity = memory_capacity.where(
            memory_capacity > 0
        )

        memory_usage_percent = (
            df["Memory usage [KB]"] /
            valid_memory_capacity
        ) * 100

        unique_timestamps = (
            timestamp.dropna().drop_duplicates().sort_values()
        )

        intervals = unique_timestamps.diff().dropna()

        duplicate_count = int(timestamp.duplicated().sum())

        result = {
            "VM_ID": file_path.stem,
            "File": file_path.name,
            "Status": "OK",

            # Data size and timeline
            "Records": len(df),
            "Unique_Timestamps": len(unique_timestamps),
            "Duplicate_Timestamps": duplicate_count,
            "Duplicate_Percent": (
                duplicate_count / len(df) * 100
                if len(df) else None
            ),
            "First_Timestamp": timestamp.min(),
            "Last_Timestamp": timestamp.max(),
            "Duration_Days": (
                (timestamp.max() - timestamp.min()) / 86400
                if timestamp.notna().any() else None
            ),
            "Median_Interval_Seconds": intervals.median(),
            "Min_Interval_Seconds": intervals.min(),
            "Max_Interval_Seconds": intervals.max(),

            # CPU specifications
            "CPU_Cores": cpu_cores.median(),
            "CPU_Cores_Min": cpu_cores.min(),
            "CPU_Cores_Max": cpu_cores.max(),
            "CPU_Capacity_Min_MHz": cpu_capacity.min(),
            "CPU_Capacity_Max_MHz": cpu_capacity.max(),
            "CPU_Capacity_Changes": cpu_capacity.nunique(),

            # Memory specifications
            "Memory_Capacity_Min_KB": memory_capacity.min(),
            "Memory_Capacity_Max_KB": memory_capacity.max(),
            "Memory_Capacity_Changes": memory_capacity.nunique(),
            "Zero_Memory_Capacity_Records": int(
                (memory_capacity <= 0).sum()
            ),

            # CPU utilization
            "CPU_Average_Percent": cpu_usage.mean(),
            "CPU_Median_Percent": cpu_usage.median(),
            "CPU_P90_Percent": percentile(cpu_usage, 0.90),
            "CPU_P95_Percent": percentile(cpu_usage, 0.95),
            "CPU_Max_Percent": cpu_usage.max(),

            # Memory utilization
            "Memory_Average_Percent": memory_usage_percent.mean(),
            "Memory_Median_Percent": memory_usage_percent.median(),
            "Memory_P90_Percent": percentile(
                memory_usage_percent, 0.90
            ),
            "Memory_P95_Percent": percentile(
                memory_usage_percent, 0.95
            ),
            "Memory_Max_Percent": memory_usage_percent.max(),

            # Data quality
            "Missing_Values": int(df.isna().sum().sum()),
            "Invalid_Numeric_Values": int(
                df[NUMERIC_COLUMNS].isna().sum().sum()
            ),
        }

        return result

    except Exception as error:
        return {
            "VM_ID": file_path.stem,
            "File": file_path.name,
            "Status": f"ERROR: {error}"
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        required=True
    )

    parser.add_argument(
        "--output",
        default="data/vm_summary.csv"
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    files = sorted(
        list(data_dir.glob("*.csv")) +
        list(data_dir.glob("*.fcsv"))
    )

    if not files:
        raise FileNotFoundError(
            f"No VM files found in {data_dir}"
        )

    print(f"Found {len(files)} VM files.")

    results = []

    for index, file_path in enumerate(files, start=1):
        result = inspect_vm(file_path)
        results.append(result)

        print(
            f"[{index}/{len(files)}] "
            f"{file_path.name}: {result['Status']}"
        )

    summary = pd.DataFrame(results)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(output_path, index=False)

    successful = (summary["Status"] == "OK").sum()

    print("\n========== INSPECTION COMPLETE ==========")
    print(f"Total files: {len(files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(files) - successful}")
    print(f"Output: {output_path.resolve()}")


if __name__ == "__main__":
    main()

#py Data_Investigation/inspect_data.py --data-dir "Data\fastStorage\2013-8"