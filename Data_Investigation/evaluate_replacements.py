
from pathlib import Path
from itertools import combinations

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = ROOT / "Data" / "fastStorage" / "2013-8"
SELECTED_FILE = ROOT / "data" / "selected_vms.csv"
POOL_FILE = ROOT / "data" / "eligible_vm_pool.csv"

OUTPUT_FOLDER = ROOT / "data"

CANDIDATES = [392, 145, 772, 371, 1228]

REMOVE_VMS = [598, 599]

CORRELATION_THRESHOLD = 0.90
MIN_OVERLAP_PERCENTAGE = 80
MIN_COMMON_RECORDS = 100


def load_vm_ids():

    selected = pd.read_csv(SELECTED_FILE)

    if "VM_ID" not in selected.columns:
        raise ValueError(
            f"VM_ID column not found in {SELECTED_FILE}. "
            f"Columns: {list(selected.columns)}"
        )

    original_ids = selected["VM_ID"].astype(int).tolist()

    if 597 not in original_ids:
        raise ValueError("VM 597 is not in the current selection.")

    retained_ids = [
        vm_id for vm_id in original_ids
        if vm_id not in REMOVE_VMS
    ]

    if len(retained_ids) != 18:
        raise ValueError(
            f"Expected 18 retained VMs, found {len(retained_ids)}."
        )

    return retained_ids


def load_vm_timeseries(vm_id):

    file_path = DATA_FOLDER / f"{vm_id}.csv"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(
        file_path,
        sep=r";\s*",
        engine="python"
    )

    df.columns = df.columns.str.strip()

    df["Timestamp [ms]"] = pd.to_numeric(
        df["Timestamp [ms]"],
        errors="coerce"
    )

    df["CPU usage [%]"] = pd.to_numeric(
        df["CPU usage [%]"],
        errors="coerce"
    )

    df = df[
        ["Timestamp [ms]", "CPU usage [%]"]
    ].dropna()

    if df["Timestamp [ms]"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in VM {vm_id}."
        )

    df = df.rename(columns={
        "Timestamp [ms]": "timestamp",
        "CPU usage [%]": f"VM_{vm_id}"
    })

    return df


def compare_vms(vm_a, vm_b, vm_data):

    merged = pd.merge(
        vm_data[vm_a],
        vm_data[vm_b],
        on="timestamp",
        how="inner"
    )

    common_records = len(merged)

    smaller_length = min(
        len(vm_data[vm_a]),
        len(vm_data[vm_b])
    )

    overlap = (
        common_records / smaller_length * 100
        if smaller_length > 0 else 0
    )

    correlation = None

    if common_records >= MIN_COMMON_RECORDS:

        correlation = merged[
            [f"VM_{vm_a}", f"VM_{vm_b}"]
        ].corr().iloc[0, 1]

        if pd.notna(correlation):
            correlation = float(correlation)
        else:
            correlation = None

    return {
        "VM_A": vm_a,
        "VM_B": vm_b,
        "Common_Records": common_records,
        "Overlap_Percentage": overlap,
        "Correlation": correlation
    }



def main():

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    retained_ids = load_vm_ids()

    pool = pd.read_csv(POOL_FILE)

    pool["VM_ID"] = pool["VM_ID"].astype(int)

    pool_index = pool.set_index("VM_ID")

    for candidate in CANDIDATES:

        if candidate not in pool_index.index:
            raise ValueError(
                f"Candidate VM {candidate} is missing "
                "from eligible_vm_pool.csv."
            )

        if candidate in retained_ids:
            raise ValueError(
                f"Candidate VM {candidate} is already retained."
            )

    all_ids = retained_ids + CANDIDATES

    print("========== VM SELECTION ==========")
    print(f"Retained VMs: {len(retained_ids)}")
    print(f"Candidates: {CANDIDATES}")
    print(f"Total VMs to investigate: {len(all_ids)}")


    vm_data = {}

    print("\nLoading VM time series...")

    for vm_id in all_ids:

        vm_data[vm_id] = load_vm_timeseries(vm_id)

        print(
            f"VM {vm_id}: "
            f"{len(vm_data[vm_id])} records"
        )



    print("\n========== CANDIDATE ASSESSMENT ==========")

    candidate_results = []

    for candidate in CANDIDATES:

        correlations = []
        overlaps = []
        failed_comparisons = []

        for retained in retained_ids:

            result = compare_vms(
                candidate,
                retained,
                vm_data
            )

            correlation = result["Correlation"]
            overlap = result["Overlap_Percentage"]

            if correlation is None:
                continue

            correlations.append(abs(correlation))
            overlaps.append(overlap)

            if (
                overlap < MIN_OVERLAP_PERCENTAGE
                or abs(correlation) >= CORRELATION_THRESHOLD
            ):
                failed_comparisons.append(retained)

        max_correlation = (
            max(correlations) if correlations else None
        )

        min_overlap = (
            min(overlaps) if overlaps else None
        )

        passed = (
            len(failed_comparisons) == 0
            and max_correlation is not None
            and min_overlap is not None
        )

        candidate_results.append({
            "VM_ID": candidate,
            "CPU_Cores": pool_index.loc[candidate, "CPU_Cores"],
            "CPU_Average_Percent":
                pool_index.loc[candidate, "CPU_Average_Percent"],
            "CPU_Std_Percent":
                pool_index.loc[candidate, "CPU_Std_Percent"],
            "Max_Absolute_Correlation": max_correlation,
            "Min_Overlap_Percentage": min_overlap,
            "Failed_Comparisons": len(failed_comparisons),
            "Failed_VMs": ", ".join(
                str(vm) for vm in failed_comparisons
            ),
            "Passed": passed
        })

    candidate_df = pd.DataFrame(candidate_results)

    candidate_df.to_csv(
        OUTPUT_FOLDER / "replacement_candidate_assessment.csv",
        index=False
    )

    print(
        candidate_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== CANDIDATE PAIR ASSESSMENT ==========")

    pair_results = []

    for candidate_a, candidate_b in combinations(CANDIDATES, 2):

        result = compare_vms(
            candidate_a,
            candidate_b,
            vm_data
        )

        correlation = result["Correlation"]
        overlap = result["Overlap_Percentage"]

        passed = (
            correlation is not None
            and abs(correlation) < CORRELATION_THRESHOLD
            and overlap >= MIN_OVERLAP_PERCENTAGE
        )

        std_a = float(
            pool_index.loc[candidate_a, "CPU_Std_Percent"]
        )

        std_b = float(
            pool_index.loc[candidate_b, "CPU_Std_Percent"]
        )

        max_candidate_correlation = None

        assessment_a = candidate_df[
            candidate_df["VM_ID"] == candidate_a
        ].iloc[0]

        assessment_b = candidate_df[
            candidate_df["VM_ID"] == candidate_b
        ].iloc[0]

        if (
            pd.notna(assessment_a["Max_Absolute_Correlation"])
            and pd.notna(assessment_b["Max_Absolute_Correlation"])
        ):
            max_candidate_correlation = max(
                assessment_a["Max_Absolute_Correlation"],
                assessment_b["Max_Absolute_Correlation"]
            )

        pair_results.append({
            "VM_A": candidate_a,
            "VM_B": candidate_b,
            "Correlation": correlation,
            "Overlap_Percentage": overlap,
            "Combined_CPU_Std": std_a + std_b,
            "Max_Correlation_With_Retained":
                max_candidate_correlation,
            "Both_Candidates_Passed": (
                bool(assessment_a["Passed"])
                and bool(assessment_b["Passed"])
            ),
            "Pair_Passed": passed
        })

    pair_df = pd.DataFrame(pair_results)

    pair_df.to_csv(
        OUTPUT_FOLDER / "replacement_pair_assessment.csv",
        index=False
    )

    valid_pairs = pair_df[
        (pair_df["Pair_Passed"] == True)
        & (pair_df["Both_Candidates_Passed"] == True)
    ].copy()

    if not valid_pairs.empty:


        valid_pairs["Absolute_Pair_Correlation"] = (
            valid_pairs["Correlation"].abs()
        )

        valid_pairs = valid_pairs.sort_values(
            by=[
                "Max_Correlation_With_Retained",
                "Absolute_Pair_Correlation",
                "Combined_CPU_Std"
            ],
            ascending=[True, True, False]
        )

    print("\nAll candidate pairs:")
    print(
        pair_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


    if valid_pairs.empty:

        print(
            "\nNo pair passed all the required checks."
        )

    else:

        best_pair = valid_pairs.iloc[0]

        replacements = [
            int(best_pair["VM_A"]),
            int(best_pair["VM_B"])
        ]

        final_ids = retained_ids + replacements

        final_df = pool[
            pool["VM_ID"].isin(final_ids)
        ].copy()

        final_df["Selection_Role"] = final_df["VM_ID"].apply(
            lambda vm_id:
                "Replacement" if vm_id in replacements
                else "Retained"
        )

        final_df["Selection_Order"] = final_df["VM_ID"].apply(
            lambda vm_id: final_ids.index(vm_id)
        )

        final_df = final_df.sort_values("Selection_Order")

        final_df.to_csv(
            OUTPUT_FOLDER / "proposed_final_selection.csv",
            index=False
        )

        print("\n========== RECOMMENDED REPLACEMENTS ==========")
        print(replacements)

        print("\n========== PROPOSED FINAL SELECTION ==========")
        print(final_df[
            [
                "VM_ID",
                "Selection_Role",
                "CPU_Cores",
                "CPU_Average_Percent",
                "CPU_Std_Percent"
            ]
        ].to_string(index=False))

        print(f"\nTotal selected VMs: {len(final_df)}")

        print(
            "\nSaved: data/proposed_final_selection.csv"
        )

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
