from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "accepted_clean.pkl"
MODEL_PATH = BASE_DIR / "models" / "loan_default_model.joblib"
CAT_COLS = ["home_ownership", "purpose"]
RANDOM_STATE = 42


def main() -> None:
    df = pd.read_pickle(DATA_PATH)
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    all_features = [c for c in df.columns if c != "target"]
    _, X_test, _, y_test = train_test_split(
        df[all_features], df["target"], test_size=0.2, stratify=df["target"], random_state=RANDOM_STATE
    )

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    selected_features = artifact["features"]
    best_th = artifact["threshold_reject"]

    probs = model.predict_proba(X_test[selected_features])[:, 1]

    # 1. 클래스 불균형 대응 임계값별 트레이드오프 분석
    print("=== 1. 임계값(Threshold) 변화에 따른 성능 및 거절률 비교 ===")
    rows = []
    for th in [0.15, 0.18, best_th, 0.25, 0.30, 0.35, 0.50]:
        preds = (probs >= th).astype(int)
        rows.append({
            "Threshold": round(th, 2),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "F1-Score": round(f1_score(y_test, preds), 4),
            "Reject_Rate(%)": round(preds.mean() * 100, 1),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # 2. 혼동행렬 4개 그룹(TN, FP, FN, TP)별 피처 프로파일 비교
    print(f"\n=== 2. 혼동행렬 그룹별 주요 변수 평균 비교 (기준 임계값: {best_th}) ===")
    preds_best = (probs >= best_th).astype(int)
    analysis_df = X_test.copy()
    analysis_df["y_true"] = y_test.values
    analysis_df["y_pred"] = preds_best
    analysis_df["pred_prob"] = probs

    conditions = [
        (analysis_df["y_true"] == 0) & (analysis_df["y_pred"] == 0),
        (analysis_df["y_true"] == 0) & (analysis_df["y_pred"] == 1),
        (analysis_df["y_true"] == 1) & (analysis_df["y_pred"] == 0),
        (analysis_df["y_true"] == 1) & (analysis_df["y_pred"] == 1),
    ]
    labels = ["TN (정상->승인)", "FP (정상->거절)", "FN (부실->승인)", "TP (부실->거절)"]
    analysis_df["Group"] = np.select(conditions, labels, default="Other")

    check_cols = [
        "pred_prob",
        "term",
        "fico_score",
        "recent_acc_ratio",
        "post_loan_dti",
        "fico_to_lti",
        "revol_util",
        "inq_last_6mths",
        "disposable_monthly_inc",
    ]
    summary = analysis_df.groupby("Group")[check_cols].mean().loc[labels].round(3)
    print(summary.to_string())


if __name__ == "__main__":
    main()