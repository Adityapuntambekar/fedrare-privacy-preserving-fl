"""
Prints per-hospital dataset size and class balance so the non-IID-ness of the
partitioning can be shown/quoted in the README.

Run: python data/partition_stats.py
"""

import os
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARTITIONS_DIR = os.path.join(THIS_DIR, "partitions")
CLASS_NAMES = {0: "C (censored/alive)", 1: "CL (transplant)", 2: "D (death)"}


def main():
    hospital_dirs = sorted(
        d for d in os.listdir(PARTITIONS_DIR)
        if os.path.isdir(os.path.join(PARTITIONS_DIR, d))
    )

    print("=" * 78)
    print("PER-HOSPITAL PARTITION STATISTICS (demonstrates non-IID split)")
    print("=" * 78)

    summary_rows = []
    for hosp in hospital_dirs:
        hosp_dir = os.path.join(PARTITIONS_DIR, hosp)
        train_df = pd.read_csv(os.path.join(hosp_dir, "train.csv"))
        test_df = pd.read_csv(os.path.join(hosp_dir, "test.csv"))
        full_df = pd.concat([train_df, test_df], ignore_index=True)

        print(f"\n--- {hosp} ---")
        print(f"  total patients : {len(full_df)}  (train={len(train_df)}, test={len(test_df)})")

        # Class balance
        counts = full_df["Status"].value_counts().sort_index()
        pct = (counts / len(full_df) * 100).round(1)
        for cls_id in [0, 1, 2]:
            c = int(counts.get(cls_id, 0))
            p = float(pct.get(cls_id, 0.0))
            print(f"    class {cls_id} {CLASS_NAMES[cls_id]:22s}: n={c:3d}  ({p:5.1f}%)")

        # Stage distribution (Stage column is standard-scaled; show mean/std as a
        # proxy for which disease-severity sub-population this hospital serves)
        stage_mean = full_df["Stage"].mean()
        stage_std = full_df["Stage"].std()
        print(f"    Stage (scaled) mean={stage_mean:+.2f} std={stage_std:.2f}  "
              f"<- different hospitals should show clearly different means")

        summary_rows.append({
            "hospital": hosp,
            "n_total": len(full_df),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "pct_class_C": float(pct.get(0, 0.0)),
            "pct_class_CL": float(pct.get(1, 0.0)),
            "pct_class_D": float(pct.get(2, 0.0)),
            "stage_scaled_mean": round(stage_mean, 3),
        })

    print("\n" + "=" * 78)
    print("SUMMARY TABLE")
    print("=" * 78)
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    out_path = os.path.join(PARTITIONS_DIR, "partition_summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\nSaved summary to {out_path}")
    print("\nNote the spread in 'stage_scaled_mean' and class percentages across "
          "hospitals: each hospital sees a different disease-severity sub-population "
          "(non-IID), which is exactly the scenario where federated learning across "
          "hospitals should outperform any single hospital training alone -- while "
          "keeping each hospital's raw patient data local (never leaving the hospital).")


if __name__ == "__main__":
    main()
