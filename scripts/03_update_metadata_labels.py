"""frames.csv에 anomaly_type/zone/excluded 컬럼을 추가하고,
case1 작업자 개입 구간(078695~078780)을 제외 처리한다.
"""
import csv

from config import FRAMES_CSV

CSV_PATH = FRAMES_CSV

INTERVENTION_START = 78695
INTERVENTION_END = 78780
ANOMALY_TYPE = "remnant_stuck_outlet"  # 잔재 미낙하/걸림 (배출측)
ZONE = "C_outlet"


def main():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    excluded_count = 0
    abnormal_count = 0

    for row in rows:
        row.setdefault("anomaly_type", "")
        row.setdefault("zone", "")
        row.setdefault("excluded", "False")
        row.setdefault("exclude_reason", "")

        if row["label"] != "abnormal":
            continue

        frame_idx = int(row["frame_idx"])
        is_intervention = row["case_id"] == "case1" and INTERVENTION_START <= frame_idx <= INTERVENTION_END

        row["anomaly_type"] = ANOMALY_TYPE
        row["zone"] = ZONE

        if is_intervention:
            row["label"] = "excluded"
            row["excluded"] = "True"
            row["exclude_reason"] = "worker_intervention"
            excluded_count += 1
        else:
            abnormal_count += 1

    fieldnames = ["frame_idx", "timestamp_sec", "timestamp_hms", "label", "case_id",
                  "file_path", "resized_path", "anomaly_type", "zone", "excluded", "exclude_reason"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"abnormal (유지): {abnormal_count}")
    print(f"excluded (작업자 개입, 제외): {excluded_count}")
    print(f"normal: {sum(1 for r in rows if r['label'] == 'normal')}")
    print(f"total rows: {len(rows)}")


if __name__ == "__main__":
    main()
