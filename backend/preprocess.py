from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ACC_PATH = DATA_DIR / "accepted_2007_to_2018Q4.csv.gz"

MAIN_PURPOSES = {
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "major_purchase",
    "small_business",
    "car",
}

FINAL_FEATURE_COLS = [
    "loan_amnt",
    "term",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "purpose",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "acc_open_past_24mths",
    "mort_acc",
    "pub_rec",
    "revol_util",
    "post_loan_dti",
    "fico_score",
    "credit_history_years",
    "disposable_monthly_inc",
    "fico_to_lti",
    "credit_hunger_score",
    "recent_acc_ratio",
    "avg_acc_tenure",
]


def parse_emp_length(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace({"< 1 year": "0", "10+ years": "10", "nan": np.nan, "None": np.nan})
    extracted = s.str.extract(r"(\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce")


def build_features(df: pd.DataFrame, is_serving: bool = False) -> pd.DataFrame:
    """
    학습(preprocess.py)과 추론(FastAPI)이 공유하는 단일 전처리·파생변수 생성 함수
    """
    df = df.copy()

    # 1. 기본 타입 변환 및 이상치 클리핑 (EDA 분위수 기준)
    if "emp_length" in df.columns and not pd.api.types.is_numeric_dtype(df["emp_length"]):
        df["emp_length"] = parse_emp_length(df["emp_length"])
    else:
        df["emp_length"] = pd.to_numeric(df["emp_length"], errors="coerce")

    if not pd.api.types.is_numeric_dtype(df["term"]):
        df["term"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    else:
        df["term"] = pd.to_numeric(df["term"], errors="coerce")

    df["annual_inc"] = pd.to_numeric(df["annual_inc"], errors="coerce").clip(10_000, 250_000)
    df["dti"] = pd.to_numeric(df["dti"], errors="coerce")
    df["dti"] = df["dti"].where(df["dti"] >= 0, np.nan).clip(0, 80)

    df["revol_util"] = pd.to_numeric(df["revol_util"], errors="coerce").clip(0, 100)
    df["open_acc"] = pd.to_numeric(df["open_acc"], errors="coerce").clip(0, 35)
    df["total_acc"] = pd.to_numeric(df["total_acc"], errors="coerce").clip(1, 80)
    df["acc_open_past_24mths"] = pd.to_numeric(df["acc_open_past_24mths"], errors="coerce").clip(0, 20)
    df["mort_acc"] = pd.to_numeric(df["mort_acc"], errors="coerce").clip(0, 10)
    df["pub_rec"] = pd.to_numeric(df["pub_rec"], errors="coerce").clip(0, 5)
    df["delinq_2yrs"] = pd.to_numeric(df["delinq_2yrs"], errors="coerce").clip(0, 10)
    df["inq_last_6mths"] = pd.to_numeric(df["inq_last_6mths"], errors="coerce").clip(0, 6)

    # 서빙(앱 추론) 시 사용자가 비워둘 수 있는 이력 항목 기본값 0 방어
    if is_serving:
        for col in ["delinq_2yrs", "pub_rec", "inq_last_6mths", "acc_open_past_24mths", "mort_acc"]:
            df[col] = df[col].fillna(0)

    # 2. 도메인 파생변수 8종 생성
    # (1) fico_score
    if "fico_score" not in df.columns:
        df["fico_score"] = ((df["fico_range_low"] + df["fico_range_high"]) / 2.0).clip(300, 850)
    else:
        df["fico_score"] = pd.to_numeric(df["fico_score"], errors="coerce").clip(300, 850)

    # (2) credit_history_years (서빙 시에는 앱에서 연 단위 경력을 직접 입력받음)
    if not is_serving and "credit_history_years" not in df.columns:
        issue_dt = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
        earliest_dt = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
        df["credit_history_years"] = ((issue_dt - earliest_dt).dt.days / 365.25).clip(0, 45)
    else:
        df["credit_history_years"] = pd.to_numeric(df["credit_history_years"], errors="coerce").clip(0, 45)

    # 중간 계산용 임시 변수 (반환 시 제외)
    monthly_inc = df["annual_inc"] / 12.0
    est_monthly_payment = df["loan_amnt"] / df["term"]
    existing_monthly_debt = monthly_inc * (df["dti"] / 100.0)
    loan_to_income = df["loan_amnt"] / df["annual_inc"]
    total_acc_safe = df["total_acc"].fillna(df["open_acc"]).clip(lower=1)

    # (3) post_loan_dti (기존 dti 대체)
    df["post_loan_dti"] = (
        df["dti"] + (est_monthly_payment / monthly_inc) * 100.0
    ).clip(0, 120)

    # (4) disposable_monthly_inc (월 가처분 여유 소득)
    df["disposable_monthly_inc"] = monthly_inc - existing_monthly_debt - est_monthly_payment

    # (5) fico_to_lti (신용점수 대비 대출 비율 방어력)
    df["fico_to_lti"] = df["fico_score"] / (loan_to_income + 0.05)

    # (6) credit_hunger_score (단기 급전 수요·신용 확장 시너지)
    df["credit_hunger_score"] = df["inq_last_6mths"] * df["acc_open_past_24mths"]

    # (7) recent_acc_ratio (전체 계좌 대비 최근 2년 신규 계좌 비율)
    df["recent_acc_ratio"] = df["acc_open_past_24mths"] / total_acc_safe

    # (8) avg_acc_tenure (계좌당 평균 유지 기간)
    df["avg_acc_tenure"] = df["credit_history_years"] / total_acc_safe

    # 3. 범주형 변수 정리 (category 타입 고정)
    home_ownership = df["home_ownership"].astype("string").str.strip().str.upper()
    df["home_ownership"] = home_ownership.replace({"ANY": "OTHER", "NONE": "OTHER"}).fillna("OTHER")

    purpose = df["purpose"].astype("string").str.strip().str.lower()
    df["purpose"] = purpose.where(purpose.isin(MAIN_PURPOSES), "other").fillna("other")

    for cat_col in ["home_ownership", "purpose"]:
        df[cat_col] = df[cat_col].astype("category")

    # 중복 원본 변수(dti, loan_to_income, est_monthly_payment, fico_range_*, issue_d, earliest_cr_line)는
    # FINAL_FEATURE_COLS에 포함하지 않음으로써 자동 제거
    keep_cols = FINAL_FEATURE_COLS + (["target"] if "target" in df.columns else [])
    return df[keep_cols].copy()


def main() -> None:
    print("1. Accepted 원본 데이터 로딩 중...")
    use_cols = [
        "loan_amnt",
        "term",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "issue_d",
        "loan_status",
        "purpose",
        "dti",
        "delinq_2yrs",
        "earliest_cr_line",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "open_acc",
        "total_acc",
        "pub_rec",
        "revol_util",
        "acc_open_past_24mths",
        "mort_acc",
    ]
    acc = pd.read_csv(ACC_PATH, usecols=use_cols, low_memory=False)

    # 상환 완료(0) vs 부도(1) 확정 건만 필터링
    df = acc[acc["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    print(f"2. 확정 건 필터링 완료: {len(df):,}행 (부도율: {df['target'].mean() * 100:.2f}%)")

    # 연소득 0 이하 비정상 표본 제거 후 단일 패스 파생변수 생성
    df["annual_inc"] = pd.to_numeric(df["annual_inc"], errors="coerce")
    df = df[df["annual_inc"] > 0].copy()

    clean_df = build_features(df, is_serving=False)

    out_path = DATA_DIR / "accepted_clean.pkl"
    clean_df.to_pickle(out_path)

    print("\n" + "=" * 75)
    print(f"전처리 완료: {out_path.name} ({len(clean_df):,}행 × {len(clean_df.columns)}열)")
    print("=" * 75)
    print("\n--- 정제 후 결측치 비율 (%) ---")
    print((clean_df.isna().mean() * 100).round(2).to_string())
    print("\n--- 정제 후 수치형 변수 요약 통계 ---")
    print(clean_df.describe().round(2).to_string())


if __name__ == "__main__":
    main()