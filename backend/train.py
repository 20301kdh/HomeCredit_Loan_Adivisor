import time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

CLEAN_DATA_PATH = DATA_DIR / "accepted_clean.pkl"
CAT_COLS = ["home_ownership", "purpose"]
TOP_K_FEATURES = 19
RANDOM_STATE = 42


def build_sklearn_pipelines(feature_cols: list[str]) -> tuple[Pipeline, Pipeline]:
    """Random Forest 및 MLP용 누수 방지 전처리 Pipeline (폴드 내부 fit 전용)"""
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    cat_cols = [c for c in feature_cols if c in CAT_COLS]

    rf_prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
        ]
    )
    rf_pipe = Pipeline([
        ("prep", rf_prep),
        (
            "model",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])

    mlp_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    mlp_pipe = Pipeline([
        ("prep", mlp_prep),
        (
            "model",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                batch_size=1024,
                max_iter=20,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    return rf_pipe, mlp_pipe


def compare_four_models(X_sample: pd.DataFrame, y_sample: pd.Series) -> pd.DataFrame:
    """20% 계층적 샘플에서 4종 모델 Stratified 5-Fold CV 비교"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    feature_cols = X_sample.columns.tolist()

    model_names = ["Random Forest (Baseline)", "LightGBM", "MLP (Neural Net)"]
    if HAS_XGB:
        model_names.insert(2, "XGBoost")
    else:
        print("[안내] xgboost 미설치로 3개 모델만 비교합니다. (pip install xgboost)")

    results = []
    for name in model_names:
        roc_scores, pr_scores = [], []
        t0 = time.perf_counter()

        for tr_idx, va_idx in skf.split(X_sample, y_sample):
            X_tr, X_va = X_sample.iloc[tr_idx], X_sample.iloc[va_idx]
            y_tr, y_va = y_sample.iloc[tr_idx], y_sample.iloc[va_idx]

            if name == "Random Forest (Baseline)":
                rf_pipe, _ = build_sklearn_pipelines(feature_cols)
                rf_pipe.fit(X_tr, y_tr)
                preds = rf_pipe.predict_proba(X_va)[:, 1]

            elif name == "LightGBM":
                model = lgb.LGBMClassifier(
                    n_estimators=500,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                )
                model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                preds = model.predict_proba(X_va)[:, 1]

            elif name == "XGBoost":
                model = xgb.XGBClassifier(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    enable_categorical=True,
                    eval_metric="auc",
                    early_stopping_rounds=30,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
                model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                preds = model.predict_proba(X_va)[:, 1]

            elif name == "MLP (Neural Net)":
                _, mlp_pipe = build_sklearn_pipelines(feature_cols)
                mlp_pipe.fit(X_tr, y_tr)
                preds = mlp_pipe.predict_proba(X_va)[:, 1]

            roc_scores.append(roc_auc_score(y_va, preds))
            pr_scores.append(average_precision_score(y_va, preds))

        elapsed = time.perf_counter() - t0
        roc_m, roc_s = np.mean(roc_scores), np.std(roc_scores)
        pr_m, pr_s = np.mean(pr_scores), np.std(pr_scores)

        results.append({
            "Model": name,
            "CV ROC-AUC": f"{roc_m:.5f} (±{roc_s:.5f})",
            "CV PR-AUC": f"{pr_m:.5f} (±{pr_s:.5f})",
            "Total Time (s)": round(elapsed, 1),
        })
        print(f"  - {name:<24} | ROC: {roc_m:.5f} | PR: {pr_m:.5f} | {elapsed:.1f}s")

    return pd.DataFrame(results)


def select_features_by_permutation(
    X_sample: pd.DataFrame, y_sample: pd.Series, top_k: int = TOP_K_FEATURES
) -> list[str]:
    """Permutation Importance 기반 핵심 피처 선별"""
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=RANDOM_STATE
    )
    selector = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    selector.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    perm = permutation_importance(
        selector,
        X_va,
        y_va,
        n_repeats=5,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame({
            "feature": X_sample.columns,
            "perm_importance": perm.importances_mean,
            "std": perm.importances_std,
        })
        .sort_values("perm_importance", ascending=False)
        .reset_index(drop=True)
    )
    print("\n[Permutation Importance 순위]")
    print(imp_df.to_string(index=False))

    selected = imp_df["feature"].head(top_k).tolist()
    dropped = imp_df["feature"].iloc[top_k:].tolist()
    print(f"\n--> 상위 {top_k}개 피처 확정 (제외 피처: {dropped})")
    return selected


def find_best_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """F1-Score 균형 최적 임계값 탐색"""
    best_th, best_f1 = 0.25, 0.0
    for th in np.arange(0.15, 0.46, 0.01):
        score = f1_score(y_true, (y_prob >= th).astype(int))
        if score > best_f1:
            best_f1 = score
            best_th = float(round(th, 2))
    return best_th


def main() -> None:
    print("1. 전처리 완료 데이터(accepted_clean.pkl) 로딩 중...")
    df = pd.read_pickle(CLEAN_DATA_PATH)
    all_features = [c for c in df.columns if c != "target"]

    cat_categories: dict[str, list[str]] = {}
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")
            cat_categories[col] = df[col].cat.categories.tolist()

    X = df[all_features]
    y = df["target"]

    # 2. 최종 평가용 Final Test Set(20%) 사전 격리
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"2. 격리 완료 — Dev: {len(X_dev):,}행 | Final Test: {len(X_test):,}행")

    # 3. 탐색용 20% 계층적 샘플 추출 (약 21.5만 건)
    X_sample, _, y_sample, _ = train_test_split(
        X_dev, y_dev, train_size=0.2, stratify=y_dev, random_state=RANDOM_STATE
    )
    print(f"\n3. 20% 샘플({len(X_sample):,}행) 4종 모델 Stratified 5-Fold CV 비교:")
    comp_df = compare_four_models(X_sample, y_sample)
    print("\n[4종 모델 비교 요약표]")
    print(comp_df.to_string(index=False))

    # 4. Permutation Importance 기반 핵심 피처 19개 선별
    print("\n4. Permutation Importance 기반 핵심 피처 선별 중...")
    selected_features = select_features_by_permutation(
        X_sample, y_sample, top_k=TOP_K_FEATURES
    )

    # 5. 전체 Dev Set(80%) 본 학습
    print(f"\n5. 전체 Dev Set({len(X_dev):,}행) 본 학습 진행 중...")
    X_dev_sel = X_dev[selected_features]
    X_tr_full, X_va_full, y_tr_full, y_va_full = train_test_split(
        X_dev_sel, y_dev, test_size=0.1, stratify=y_dev, random_state=RANDOM_STATE
    )

    final_model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    final_model.fit(
        X_tr_full,
        y_tr_full,
        eval_set=[(X_va_full, y_va_full)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    va_probs = final_model.predict_proba(X_va_full)[:, 1]
    best_th = find_best_f1_threshold(y_va_full, va_probs)

    # 6. 격리된 Final Test Set(20%) 최종 단회 평가
    print("\n6. 격리된 Final Test Set 최종 평가 결과:")
    test_probs = final_model.predict_proba(X_test[selected_features])[:, 1]
    test_preds = (test_probs >= best_th).astype(int)

    test_roc = roc_auc_score(y_test, test_probs)
    test_pr = average_precision_score(y_test, test_probs)
    test_f1 = f1_score(y_test, test_preds)
    test_rec = recall_score(y_test, test_preds)
    test_prec = precision_score(y_test, test_preds)
    cm = confusion_matrix(y_test, test_preds)

    print(f"  - Final Test ROC-AUC : {test_roc:.5f}")
    print(f"  - Final Test PR-AUC  : {test_pr:.5f}")
    print(f"  - 최적 임계값 (F1)   : {best_th:.2f}")
    print(f"  - F1 / Recall / Prec : {test_f1:.4f} / {test_rec:.4f} / {test_prec:.4f}")
    print(f"  - Confusion Matrix (TN, FP / FN, TP):\n{cm}")

    # 7. FastAPI 서빙 및 TreeSHAP용 아티팩트 저장
    selected_cat_cols = [c for c in CAT_COLS if c in selected_features]
    artifact_path = MODELS_DIR / "loan_default_model.joblib"
    joblib.dump(
        {
            "model": final_model,
            "features": selected_features,
            "all_engineered_features": all_features,
            "cat_cols": selected_cat_cols,
            "cat_categories": {c: cat_categories[c] for c in selected_cat_cols},
            "threshold_reject": best_th,
            "threshold_review": round(max(0.10, best_th - 0.10), 2),
        },
        artifact_path,
    )
    print(f"\n학습 및 검증 완료! 모델 저장 위치: {artifact_path}")


if __name__ == "__main__":
    main()