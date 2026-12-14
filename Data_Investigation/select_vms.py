
from pathlib import Path
import pandas as pd


SUMMARY_FILE = Path("data/vm_summary.csv")
DATA_DIRECTORY = Path("Data/fastStorage/2013-8")
OUTPUT_DIRECTORY = Path("data")

TOTAL_SERVERS = 20
SERVERS_PER_GROUP = 5

MIN_RECORDS = 8000
MIN_DURATION_DAYS = 29


def load_summary():

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Summary file not found: {SUMMARY_FILE}"
        )

    df = pd.read_csv(SUMMARY_FILE)

    return df


# ==========================================
# ELIGIBILITY FILTERING
# ==========================================

def filter_eligible_vms(df):

    eligible = df[
        (df["Status"] == "OK") &
        (df["Records"] >= MIN_RECORDS) &
        (df["Duration_Days"] >= MIN_DURATION_DAYS) &
        (df["Duplicate_Timestamps"] == 0) &
        (df["Zero_Memory_Capacity_Records"] == 0) &
        (df["CPU_Capacity_Changes"] == 1) &
        (df["Memory_Capacity_Changes"] == 1) &
        (df["CPU_Cores_Min"] > 0) &
        (df["CPU_Cores_Min"] == df["CPU_Cores_Max"]) &
        (df["CPU_Average_Percent"].between(0, 100)) &
        (df["CPU_Max_Percent"].between(0, 100)) &
        (df["Memory_Average_Percent"].between(0, 100)) &
        (df["Memory_Max_Percent"].between(0, 100))
    ].copy()

    eligible = eligible.reset_index(drop=True)

    print(f"Total VMs: {len(df)}")
    print(f"Eligible VMs: {len(eligible)}")
    print(f"Excluded VMs: {len(df) - len(eligible)}")

    return eligible


# ==========================================
# CPU VARIABILITY
# ==========================================

def calculate_cpu_variability(eligible):

    std_values = []
    cv_values = []

    print("\nCalculating CPU variability...")

    for index, row in eligible.iterrows():

        file_path = DATA_DIRECTORY / row["File"]

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        vm_data = pd.read_csv(
            file_path,
            sep=r";\s*",
            engine="python"
        )

        vm_data.columns = vm_data.columns.str.strip()

        cpu = pd.to_numeric(
            vm_data["CPU usage [%]"],
            errors="coerce"
        ).dropna()

        std = cpu.std()
        mean = cpu.mean()

        if pd.isna(std):
            std = 0.0

        if pd.isna(mean) or mean == 0:
            cv = None
        else:
            cv = std / mean

        std_values.append(std)
        cv_values.append(cv)

        print(
            f"[{index + 1}/{len(eligible)}] "
            f"VM {row['VM_ID']}: "
            f"CPU std = {std:.2f}%"
        )

    eligible["CPU_Std_Percent"] = std_values
    eligible["CPU_Coefficient_Variation"] = cv_values

    return eligible


# ==========================================
# SERVER SELECTION
# ==========================================

def select_servers(eligible):

    selected = []

    # Group 1: Lowest average CPU utilization
    low = eligible.sort_values(
        "CPU_Average_Percent",
        ascending=True
    ).head(SERVERS_PER_GROUP).copy()

    low["Selection_Group"] = "Low CPU utilization"

    selected.append(low)

    used_ids = set(low["VM_ID"])

    # Group 2: Highest average CPU utilization
    remaining = eligible[
        ~eligible["VM_ID"].isin(used_ids)
    ]

    high = remaining.sort_values(
        "CPU_Average_Percent",
        ascending=False
    ).head(SERVERS_PER_GROUP).copy()

    high["Selection_Group"] = "High CPU utilization"

    selected.append(high)

    used_ids.update(high["VM_ID"])

    # Group 3: Average CPU utilization closest to
    # the median of the eligible population
    remaining = eligible[
        ~eligible["VM_ID"].isin(used_ids)
    ].copy()

    median_cpu = eligible["CPU_Average_Percent"].median()

    remaining["Distance_From_Median"] = (
        remaining["CPU_Average_Percent"] - median_cpu
    ).abs()

    moderate = remaining.sort_values(
        "Distance_From_Median"
    ).head(SERVERS_PER_GROUP).copy()

    moderate["Selection_Group"] = "Moderate CPU utilization"

    selected.append(moderate)

    used_ids.update(moderate["VM_ID"])

    # Group 4: Highest CPU standard deviation
    remaining = eligible[
        ~eligible["VM_ID"].isin(used_ids)
    ]

    variable = remaining.sort_values(
        "CPU_Std_Percent",
        ascending=False
    ).head(SERVERS_PER_GROUP).copy()

    variable["Selection_Group"] = "Variable CPU utilization"

    selected.append(variable)

    # Combine groups
    result = pd.concat(
        selected,
        ignore_index=True
    )

    if len(result) != TOTAL_SERVERS:
        raise ValueError(
            f"Expected {TOTAL_SERVERS} servers, "
            f"selected {len(result)}."
        )

    return result

def main():

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    print("========== VM SELECTION ==========\n")

    df = load_summary()

    eligible = filter_eligible_vms(df)

    if len(eligible) < TOTAL_SERVERS:
        raise ValueError(
            "Not enough eligible VMs."
        )

    eligible = calculate_cpu_variability(eligible)

    eligible.to_csv(
        OUTPUT_DIRECTORY / "eligible_vm_pool.csv",
        index=False
    )

    selected = select_servers(eligible)

    selected.to_csv(
        OUTPUT_DIRECTORY / "selected_vms.csv",
        index=False
    )

    print("\n========== SELECTION RESULTS ==========")

    for group, group_df in selected.groupby(
        "Selection_Group",
        sort=False
    ):
        print(f"\n{group}:")

        for _, row in group_df.iterrows():
            print(
                f"VM {row['VM_ID']} | "
                f"CPU: {row['CPU_Cores']} cores | "
                f"RAM: {row['Memory_Capacity_Min_KB'] / 1024**2:.2f} GB | "
                f"Average CPU: {row['CPU_Average_Percent']:.2f}% | "
                f"CPU Std: {row['CPU_Std_Percent']:.2f}%"
            )

    print("\nTotal selected:", len(selected))

    print(
        "\nFiles generated:"
        "\n- data/eligible_vm_pool.csv"
        "\n- data/selected_vms.csv"
    )


if __name__ == "__main__":
    main()
