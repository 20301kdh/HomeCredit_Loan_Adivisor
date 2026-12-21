from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 1000)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ACC_PATH = DATA_DIR / "accepted_2007_to_2018Q4.csv.gz"


def main() -> None:
    print("=" * 75)
    print("[ACCEPTED 단일 데이터셋] 채무불이행 위험 예측용 EDA")
    print("=" * 75)

    all_cols = pd.read_csv(ACC_PATH, nrows=1, low_memory=False).columns.tolist()
    print(f"원본 전체 컬럼 수: {len(all_cols)}개\n")
    for i in range(0, len(all_cols), 10):
        print(f"  {i+1:03d}~{min(i+10, len(all_cols)):03d}: {all_cols[i:i+10]}")

    # 사후 누수(total_pymnt 등) 및 심사 후 결정 변수(int_rate, grade 등)를 제외한 사전 입력 후보군
    candidate_cols = [
        "loan_amnt",
        "term",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "issue_d",
        "loan_status",
        "purpose",
        "dti",
        "delinq_2yrs",
        "earliest_cr_line",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "mths_since_last_delinq",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "acc_open_past_24mths",
        "avg_cur_bal",
        "bc_util",
        "mort_acc",
        "percent_bc_gt_75",
        "pub_rec_bankruptcies",
        "tot_cur_bal",
    ]
    use_cols = [c for c in candidate_cols if c in all_cols]

    print(f"\n후보 컬럼 {len(use_cols)}개 로딩 중 (약 226만 행)...")
    df = pd.read_csv(ACC_PATH, usecols=use_cols, low_memory=False)
    print(f"전체 행 수: {len(df):,}행")

    # 1. 대출 상태 분포 확인
    print("\n" + "-" * 75)
    print("[1] 대출 상태(loan_status) 전체 분포")
    print("-" * 75)
    vc = df["loan_status"].value_counts(dropna=False)
    status_df = pd.DataFrame({"건수": vc, "비율_pct": (vc / len(df) * 100).round(2)})
    print(status_df.to_string())

    # 상환 완료(0) vs 부도(1) 확정 건만 필터링
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    print(f"\n학습 대상 확정 건수: {len(df):,}행 | 전체 부도율: {df['target'].mean() * 100:.2f}%")

    # 기본 수치 변환
    df["fico_score"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
    df["term_num"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    issue_dt = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    earliest_dt = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_history_years"] = (issue_dt - earliest_dt).dt.days / 365.25

    # 2. 결측치 비율 확인
    print("\n" + "-" * 75)
    print("[2] 확정 건 기준 컬럼별 결측치 비율 (%)")
    print("-" * 75)
    null_s = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
    print(null_s.to_string())

    # 3. 수치형 변수 분위수 및 부도 여부(target)와의 상관계수
    print("\n" + "-" * 75)
    print("[3] 수치형 변수 분위수 (이상치 확인) 및 target(부도) 상관계수")
    print("-" * 75)
    num_cols = [
        "loan_amnt",
        "term_num",
        "annual_inc",
        "dti",
        "fico_score",
        "credit_history_years",
        "open_acc",
        "total_acc",
        "mort_acc",
        "pub_rec",
        "pub_rec_bankruptcies",
        "delinq_2yrs",
        "inq_last_6mths",
        "revol_bal",
        "revol_util",
        "bc_util",
        "percent_bc_gt_75",
        "acc_open_past_24mths",
        "tot_cur_bal",
        "avg_cur_bal",
    ]
    num_cols = [c for c in num_cols if c in df.columns]

    q_df = df[num_cols].quantile([0.0, 0.01, 0.5, 0.99, 1.0]).T
    q_df.columns = ["min(0%)", "1%", "median(50%)", "99%", "max(100%)"]
    q_df["corr_with_target"] = df[num_cols].corrwith(df["target"])
    print(q_df.round(4).to_string())

    # 4. 주요 변수별 실제 부도율 차이 검증
    print("\n" + "-" * 75)
    print("[4] 핵심 범주형·구간별 실제 부도율(%) 검증")
    print("-" * 75)

    df["fico_bin"] = pd.cut(df["fico_score"], bins=[300, 670, 690, 710, 740, 850])
    for col in ["term", "fico_bin", "home_ownership", "verification_status", "purpose"]:
        grp = (
            df.groupby(col, observed=False)["target"]
            .agg(건수="count", 부도율_pct=lambda s: round(s.mean() * 100, 2))
            .sort_values("건수", ascending=False)
        )
        print(f"\n[{col}]")
        print(grp.to_string())


if __name__ == "__main__":
    main()