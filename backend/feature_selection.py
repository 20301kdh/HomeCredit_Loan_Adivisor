from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "accepted_clean.pkl"


def main() -> None:
    df = pd.read_pickle(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]

    # 빠른 기준점(Baseline) 및 피처 기여도 검증용 홀드아웃 분할 (8:2)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. 다중공선성 확인 (상관계수 절댓값 0.85 이상 쌍 출력)
    num_cols = X_tr.select_dtypes(exclude=["category"]).columns
    corr_matrix = X_tr[num_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr = [
        (col, row, round(upper.loc[row, col], 4))
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= 0.85
    ]

    print("=" * 70)
    print("[1] 고상관 피처 쌍 (|r| >= 0.85, SHAP 분산 주의 대상)")
    print("=" * 70)
    if high_corr:
        for c1, c2, val in sorted(high_corr, key=lambda x: -x[2]):
            print(f"  - {c1:<22} <-> {c2:<22} : r = {val}")
    else:
        print("  0.85 이상 고상관 쌍 없음")

    # 2. Baseline LightGBM 학습
    print("\n[2] Baseline LightGBM 학습 중 (전체 22개 피처)...")
    model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    va_pred = model.predict_proba(X_va)[:, 1]
    base_auc = roc_auc_score(y_va, va_pred)
    print(f"--> Baseline 검증 ROC-AUC (22개 피처): {base_auc:.5f}")

    # 3. Gain 중요도 + Permutation Importance (검증셋 10만 건 샘플 기준 실제 AUC 하락폭)
    print("\n[3] 피처별 실제 기여도 분석 (Permutation Importance 계산 중)...")
    X_va_sub = X_va.iloc[:100_000]
    y_va_sub = y_va.iloc[:100_000]
    sub_base_auc = roc_auc_score(y_va_sub, model.predict_proba(X_va_sub)[:, 1])

    perm = permutation_importance(
        model,
        X_va_sub,
        y_va_sub,
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )

    gains = model.booster_.feature_importance(importance_type="gain")
    summary = pd.DataFrame({
        "feature": X.columns,
        "gain": gains,
        "auc_drop_when_shuffled": perm.importances_mean,
    }).sort_values("auc_drop_when_shuffled", ascending=False)

    print(f"\n(샘플 기준 AUC: {sub_base_auc:.5f} | 수치가 0에 가까울수록 제거해도 성능 영향 없음)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()