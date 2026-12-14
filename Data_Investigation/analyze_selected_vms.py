
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = ROOT / "Data" / "fastStorage" / "2013-8"
SELECTION_FILE = ROOT / "data" / "proposed_final_selection.csv"

OUTPUT_FOLDER = ROOT / "data"
CHART_FOLDER = OUTPUT_FOLDER / "charts"

OUTPUT_SELECTION = OUTPUT_FOLDER / "selected_vms.csv"
OUTPUT_SUMMARY = OUTPUT_FOLDER / "vm_resource_summary.csv"
OUTPUT_TIMESERIES = OUTPUT_FOLDER / "vm_resource_timeseries.csv"



REPRESENTATIVE_VMS = [
    908,
    346,
    656,
    597,
    772,
    1228
]

CHART_DPI = 150


TIMESTAMP = "Timestamp [ms]"
CPU_CORES = "CPU cores"
CPU_CAPACITY = "CPU capacity provisioned [MHZ]"
CPU_USAGE = "CPU usage [MHZ]"
CPU_PERCENT = "CPU usage [%]"

MEMORY_CAPACITY = "Memory capacity provisioned [KB]"
MEMORY_USAGE = "Memory usage [KB]"

DISK_READ = "Disk read throughput [KB/s]"
DISK_WRITE = "Disk write throughput [KB/s]"

NETWORK_RECEIVED = "Network received throughput [KB/s]"
NETWORK_TRANSMITTED = "Network transmitted throughput [KB/s]"

REQUIRED_COLUMNS = [
    TIMESTAMP,
    CPU_CORES,
    CPU_CAPACITY,
    CPU_USAGE,
    CPU_PERCENT,
    MEMORY_CAPACITY,
    MEMORY_USAGE,
    DISK_READ,
    DISK_WRITE,
    NETWORK_RECEIVED,
    NETWORK_TRANSMITTED
]

NUMERIC_COLUMNS = REQUIRED_COLUMNS.copy()


def load_selection():

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(SELECTION_FILE)

    selection = pd.read_csv(SELECTION_FILE)

    if "VM_ID" not in selection.columns:
        raise ValueError(
            f"VM_ID column missing. Found: {list(selection.columns)}"
        )

    selection["VM_ID"] = selection["VM_ID"].astype(int)

    if selection["VM_ID"].duplicated().any():
        raise ValueError("Duplicate VM IDs in proposed selection.")

    if len(selection) != 20:
        raise ValueError(
            f"Expected 20 VMs, found {len(selection)}."
        )

    return selection


def load_vm(vm_id):

    file_path = DATA_FOLDER / f"{vm_id}.csv"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(
        file_path,
        sep=r";\s*",
        engine="python"
    )

    df.columns = df.columns.str.strip()

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"VM {vm_id} is missing columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    original_count = len(df)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    invalid_count = int(
        df[NUMERIC_COLUMNS].isna().sum().sum()
    )

    duplicate_timestamps = int(
        df[TIMESTAMP].duplicated().sum()
    )


    if duplicate_timestamps > 0:
        raise ValueError(
            f"VM {vm_id} has {duplicate_timestamps} duplicate timestamps."
        )

    df = df.dropna(subset=[TIMESTAMP]).copy()
    df = df.sort_values(TIMESTAMP).reset_index(drop=True)

    median_timestamp = df[TIMESTAMP].median()

    if median_timestamp > 100_000_000_000:
        timestamp_unit = "ms"
        elapsed_divisor = 86_400_000
    else:
        timestamp_unit = "s"
        elapsed_divisor = 86_400

    first_timestamp = df[TIMESTAMP].iloc[0]

    df["Elapsed_Days"] = (
        df[TIMESTAMP] - first_timestamp
    ) / elapsed_divisor

    intervals = df[TIMESTAMP].diff().dropna()

    median_interval = (
        intervals.median()
        if len(intervals) > 0 else None
    )

    if median_interval is not None:
        if timestamp_unit == "ms":
            median_interval_seconds = median_interval / 1000
        else:
            median_interval_seconds = median_interval
    else:
        median_interval_seconds = None

    valid_memory_capacity = df[MEMORY_CAPACITY] > 0

    df["Memory usage [%]"] = pd.NA

    df.loc[
        valid_memory_capacity,
        "Memory usage [%]"
    ] = (
        df.loc[valid_memory_capacity, MEMORY_USAGE]
        / df.loc[valid_memory_capacity, MEMORY_CAPACITY]
        * 100
    )

    df["VM_ID"] = vm_id

    output_columns = [
        "VM_ID",
        TIMESTAMP,
        "Elapsed_Days",
        CPU_CORES,
        CPU_CAPACITY,
        CPU_USAGE,
        CPU_PERCENT,
        MEMORY_CAPACITY,
        MEMORY_USAGE,
        "Memory usage [%]",
        DISK_READ,
        DISK_WRITE,
        NETWORK_RECEIVED,
        NETWORK_TRANSMITTED
    ]

    df = df[output_columns]

    stats = {
        "VM_ID": vm_id,
        "Records": original_count,
        "Invalid_Numeric_Values": invalid_count,
        "Duplicate_Timestamps": duplicate_timestamps,
        "Timestamp_Unit": timestamp_unit,
        "Duration_Days": (
            df["Elapsed_Days"].iloc[-1]
            if len(df) > 1 else 0
        ),
        "Median_Interval_Seconds": median_interval_seconds,
        "CPU_Cores": df[CPU_CORES].median(),
        "CPU_Capacity_MHz": df[CPU_CAPACITY].median(),
        "CPU_Average_Percent": df[CPU_PERCENT].mean(),
        "CPU_Median_Percent": df[CPU_PERCENT].median(),
        "CPU_P95_Percent": df[CPU_PERCENT].quantile(0.95),
        "CPU_Max_Percent": df[CPU_PERCENT].max(),
        "Memory_Capacity_GB": (
            df[MEMORY_CAPACITY].median() / (1024 ** 2)
        ),
        "Memory_Average_Percent": (
            df["Memory usage [%]"].mean()
        ),
        "Memory_P95_Percent": (
            df["Memory usage [%]"].quantile(0.95)
        ),
        "Memory_Max_Percent": (
            df["Memory usage [%]"].max()
        ),
        "Zero_Memory_Capacity_Records": int(
            (df[MEMORY_CAPACITY] <= 0).sum()
        ),
        "CPU_Above_100_Records": int(
            (df[CPU_PERCENT] > 100).sum()
        ),
        "Memory_Above_100_Records": int(
            (df["Memory usage [%]"] > 100).sum()
        ),
        "Disk_Read_Average_KB_s": df[DISK_READ].mean(),
        "Disk_Read_P95_KB_s": df[DISK_READ].quantile(0.95),
        "Disk_Write_Average_KB_s": df[DISK_WRITE].mean(),
        "Disk_Write_P95_KB_s": df[DISK_WRITE].quantile(0.95),
        "Network_Received_Average_KB_s": df[NETWORK_RECEIVED].mean(),
        "Network_Received_P95_KB_s": df[NETWORK_RECEIVED].quantile(0.95),
        "Network_Transmitted_Average_KB_s": df[NETWORK_TRANSMITTED].mean(),
        "Network_Transmitted_P95_KB_s": df[NETWORK_TRANSMITTED].quantile(0.95)
    }

    return df, stats



def create_chart(timeseries, column, title, ylabel, filename):

    plt.figure(figsize=(12, 6))

    for vm_id in REPRESENTATIVE_VMS:

        vm_df = timeseries[
            timeseries["VM_ID"] == vm_id
        ]

        if vm_df.empty:
            continue

        plt.plot(
            vm_df["Elapsed_Days"],
            vm_df[column],
            label=f"VM {vm_id}",
            linewidth=0.8,
            alpha=0.85
        )

    plt.title(title)
    plt.xlabel("Elapsed Time (Days)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        CHART_FOLDER / filename,
        dpi=CHART_DPI
    )

    plt.close()


def create_charts(timeseries):

    CHART_FOLDER.mkdir(parents=True, exist_ok=True)

    create_chart(
        timeseries,
        CPU_PERCENT,
        "CPU Utilization Over Time",
        "CPU Utilization (%)",
        "cpu_utilization.png"
    )

    create_chart(
        timeseries,
        "Memory usage [%]",
        "Memory Utilization Over Time",
        "Memory Utilization (%)",
        "memory_utilization.png"
    )

    create_chart(
        timeseries,
        DISK_READ,
        "Disk Read Throughput Over Time",
        "Disk Read (KB/s)",
        "disk_read.png"
    )

    create_chart(
        timeseries,
        NETWORK_RECEIVED,
        "Network Received Throughput Over Time",
        "Network Received (KB/s)",
        "network_received.png"
    )

def main():

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    selection = load_selection()

    all_timeseries = []
    all_stats = []

    print("========== RESOURCE INVESTIGATION ==========")
    print(f"Selected VMs: {len(selection)}")

    for vm_id in selection["VM_ID"]:

        print(f"\nInvestigating VM {vm_id}...")

        vm_df, stats = load_vm(vm_id)

        all_timeseries.append(vm_df)
        all_stats.append(stats)

        print(f"Records: {stats['Records']}")
        print(f"Duration: {stats['Duration_Days']:.2f} days")
        print(
            f"CPU average: "
            f"{stats['CPU_Average_Percent']:.2f}%"
        )
        print(
            f"Memory average: "
            f"{stats['Memory_Average_Percent']:.2f}%"
        )

    timeseries = pd.concat(
        all_timeseries,
        ignore_index=True
    )

    summary = pd.DataFrame(all_stats)

    selection.to_csv(
        OUTPUT_SELECTION,
        index=False
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    timeseries.to_csv(
        OUTPUT_TIMESERIES,
        index=False
    )

    create_charts(timeseries)

    # Final report

    print("\n========== DATA QUALITY SUMMARY ==========")

    print(
        f"Total observations: {len(timeseries)}"
    )

    print(
        f"Total invalid numeric values: "
        f"{summary['Invalid_Numeric_Values'].sum()}"
    )

    print(
        f"Total duplicate timestamps: "
        f"{summary['Duplicate_Timestamps'].sum()}"
    )

    print(
        f"Zero memory-capacity observations: "
        f"{summary['Zero_Memory_Capacity_Records'].sum()}"
    )

    print(
        f"CPU observations above 100%: "
        f"{summary['CPU_Above_100_Records'].sum()}"
    )

    print(
        f"Memory observations above 100%: "
        f"{summary['Memory_Above_100_Records'].sum()}"
    )

    print("\n========== RESOURCE SUMMARY ==========")

    print(
        summary[
            [
                "VM_ID",
                "CPU_Average_Percent",
                "CPU_P95_Percent",
                "Memory_Average_Percent",
                "Memory_P95_Percent",
                "Disk_Read_Average_KB_s",
                "Disk_Write_Average_KB_s",
                "Network_Received_Average_KB_s",
                "Network_Transmitted_Average_KB_s"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\n========== OUTPUT FILES ==========")
    print(OUTPUT_SELECTION)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_TIMESERIES)

    print("\nCharts:")
    print(CHART_FOLDER)

    print("\nResource investigation completed.")


if __name__ == "__main__":
    main()
