from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

if __package__:
    from .preprocess import build_features
else:
    from preprocess import build_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "loan_default_model.joblib"

# 1. 학습 완료 모델 및 메타데이터 로드
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
SELECTED_FEATURES: list[str] = artifact["features"]
CAT_COLS: list[str] = artifact["cat_cols"]
CAT_CATEGORIES: dict[str, list[str]] = artifact["cat_categories"]
THRESHOLD_REJECT: float = artifact["threshold_reject"]  # 0.21
THRESHOLD_REVIEW: float = artifact["threshold_review"]  # max(0.10, THRESHOLD_REJECT - 0.10)

# TreeSHAP 설명기 초기화 (서버 시작 시 1회만 생성)
explainer = shap.TreeExplainer(model)

app = FastAPI(
    title="Loan Approval & Rejection Reason Advisor API",
    description="LightGBM + TreeSHAP 기반 대출 승인 사전 진단 및 거절 사유 분석 API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # If authentication is added, specify trusted origins before enabling credentials.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 19개 핵심 피처별 한글명 및 위험 기여 시 개선 가이드
FEATURE_META: dict[str, dict[str, str]] = {
    "term": {
        "label": "대출 상환 기간",
        "advice": "상환 기간을 60개월에서 36개월로 단축하면 부실 위험도가 크게 낮아집니다.",
    },
    "fico_score": {
        "label": "신용점수 (FICO)",
        "advice": "연체 없는 카드 상환과 기존 소액 채무 정리를 통해 신용점수를 먼저 높여보세요.",
    },
    "recent_acc_ratio": {
        "label": "최근 2년 신규 계좌 집중도",
        "advice": "최근 2년 내 신규 계좌 개설 비중이 높습니다. 추가 카드·대출 개설을 자제하세요.",
    },
    "post_loan_dti": {
        "label": "대출 후 총부채상환비율 (DTI)",
        "advice": "소득 대비 월 원리금 부담이 큽니다. 신청 금액을 줄이거나 기존 부채를 일부 상환하세요.",
    },
    "fico_to_lti": {
        "label": "신용점수 대비 대출 규모 균형",
        "advice": "현재 신용점수와 연소득에 비해 희망 대출 금액이 과도하게 설정되어 있습니다.",
    },
    "purpose": {
        "label": "대출 신청 목적",
        "advice": "입력된 대출 목적이 위험 분석에 반영되었습니다.",
    },
    "home_ownership": {
        "label": "주거 형태",
        "advice": "입력된 주거 형태가 위험 분석에 반영되었습니다.",
    },
    "mort_acc": {
        "label": "주택담보대출 계좌 수",
        "advice": "부동산 담보 이력이 부족하여 무담보 신용 리스크가 상대적으로 높게 평가되었습니다.",
    },
    "emp_length": {
        "label": "현 직장 근속 연수",
        "advice": "입력된 근속 연수가 위험 분석에 반영되었습니다.",
    },
    "revol_util": {
        "label": "신용카드(리볼빙) 한도 사용률",
        "advice": "신용카드 한도 소진율을 30% 이하로 낮추면 단기간에 심사 점수를 개선할 수 있습니다.",
    },
    "inq_last_6mths": {
        "label": "최근 6개월 신용조회 횟수",
        "advice": "단기간 다수의 대출·카드 조회 이력이 있습니다. 3~6개월간 추가 조회를 피하세요.",
    },
    "loan_amnt": {
        "label": "희망 대출 금액",
        "advice": "희망 대출 원금을 15~20% 하향 조정하면 승인 가능성이 높아집니다.",
    },
    "delinq_2yrs": {
        "label": "최근 2년 연체 이력",
        "advice": "최근 2년 내 연체 기록이 감점 요인으로 작용했습니다.",
    },
    "disposable_monthly_inc": {
        "label": "대출 상환 후 월 가처분소득",
        "advice": "원리금 납부 후 남는 월 여유 자금이 부족합니다. 상환 여력 확보가 필요합니다.",
    },
    "credit_history_years": {
        "label": "신용 거래 기간",
        "advice": "입력된 신용 거래 기간이 위험 분석에 반영되었습니다.",
    },
    "credit_hunger_score": {
        "label": "단기 자금 수요 지수",
        "advice": "최근 신용 조회와 신규 계좌 개설이 동시에 증가해 자금 압박 신호로 감지되었습니다.",
    },
    "open_acc": {
        "label": "현재 유효 신용 계좌 수",
        "advice": "불필요하게 열려 있는 마이너스통장·미사용 카드를 정리해 계좌 수를 줄여보세요.",
    },
    "total_acc": {
        "label": "누적 총 신용 계좌 수",
        "advice": "누적 신용 계좌 수 자체가 위험 분석에 반영되었습니다.",
    },
    "acc_open_past_24mths": {
        "label": "최근 24개월 신규 개설 계좌 수",
        "advice": "최근 2년간 신규 개설한 금융 계좌 수가 많아 부실 위험도가 상승했습니다.",
    },
}


class LoanApplicationRequest(BaseModel):
    loan_amnt: float = Field(..., gt=0, description="신청 대출 금액 ($)", examples=[15000])
    term: Literal[36, 60] = Field(36, description="상환 기간 (36 또는 60개월)", examples=[60])
    annual_inc: float = Field(..., gt=0, description="연간 소득 ($)", examples=[65000])
    dti: float = Field(..., ge=0, description="기존 총부채상환비율 (%)", examples=[18.5])
    fico_score: float = Field(..., ge=300, le=850, description="FICO 신용점수", examples=[680])
    emp_length: float | None = Field(None, ge=0, le=10, description="근속 연수 (0~10년)", examples=[2.0])
    home_ownership: Literal["MORTGAGE", "RENT", "OWN", "ANY", "OTHER", "NONE"] | None = Field(
        "RENT", description="주거 형태"
    )
    purpose: str = Field("debt_consolidation", description="대출 목적", examples=["debt_consolidation"])
    revol_util: float = Field(45.0, ge=0, le=150, description="리볼빙 한도 사용률 (%)", examples=[68.0])
    inq_last_6mths: int = Field(0, ge=0, description="최근 6개월 신용조회 횟수", examples=[2])
    delinq_2yrs: int = Field(0, ge=0, description="최근 2년 연체 횟수", examples=[0])
    open_acc: int = Field(10, ge=1, description="현재 보유 유효 계좌 수", examples=[12])
    total_acc: int = Field(20, ge=1, description="누적 총 신용 계좌 수", examples=[22])
    acc_open_past_24mths: int = Field(3, ge=0, description="최근 24개월 신규 계좌 수", examples=[6])
    mort_acc: int = Field(1, ge=0, description="주택담보대출 계좌 수", examples=[0])
    pub_rec: int | None = Field(
        0,
        ge=0,
        description="공적 파산/압류 기록 수 (현재 모델 입력 피처에는 사용되지 않음)",
        examples=[0],
    )
    credit_history_years: float = Field(12.0, ge=0, description="신용 거래 기간 (년)", examples=[8.0])

    @model_validator(mode="after")
    def validate_account_relationships(self) -> "LoanApplicationRequest":
        if self.open_acc > self.total_acc:
            raise ValueError("open_acc must not exceed total_acc")
        if self.acc_open_past_24mths > self.total_acc:
            raise ValueError("acc_open_past_24mths must not exceed total_acc")
        return self


def build_feature_row(req: LoanApplicationRequest) -> pd.DataFrame:
    """사용자 입력을 공통 학습 전처리에 통과시켜 모델 입력으로 변환"""
    raw_df = pd.DataFrame([{
        "loan_amnt": req.loan_amnt,
        "term": req.term,
        "emp_length": req.emp_length,
        "home_ownership": req.home_ownership,
        "annual_inc": req.annual_inc,
        "purpose": req.purpose,
        "dti": req.dti,
        "delinq_2yrs": req.delinq_2yrs,
        "inq_last_6mths": req.inq_last_6mths,
        "open_acc": req.open_acc,
        "total_acc": req.total_acc,
        "acc_open_past_24mths": req.acc_open_past_24mths,
        "mort_acc": req.mort_acc,
        "pub_rec": req.pub_rec,
        "revol_util": req.revol_util,
        "fico_score": req.fico_score,
        "credit_history_years": req.credit_history_years,
    }])
    row_df = build_features(raw_df, is_serving=True)[SELECTED_FEATURES]

    for col in CAT_COLS:
        if col in row_df.columns:
            row_df[col] = pd.Categorical(row_df[col], categories=CAT_CATEGORIES[col])

    return row_df


def _rounded_json_number(value: object, digits: int) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _feature_advice(feature: str, value: object, req: LoanApplicationRequest) -> str:
    if feature == "home_ownership":
        if req.home_ownership is None:
            return "주거 형태가 입력되지 않아 모델에서는 기타(OTHER)로 평가했습니다."
        home = req.home_ownership.strip().upper()
        if home == "RENT":
            return "임대 거주 형태가 위험 분석에 반영되었습니다."
        if home == "OWN":
            return "자가 거주 형태가 위험 분석에 반영되었습니다."
        if home == "MORTGAGE":
            return "모기지 보유 주거 형태가 위험 분석에 반영되었습니다."
        return "입력된 주거 형태는 모델에서 기타(OTHER) 범주로 평가되었습니다."

    if feature == "purpose":
        entered_purpose = req.purpose.strip()
        normalized_purpose = str(value).strip().lower() if value is not None else "other"
        if normalized_purpose == "other" and entered_purpose.lower() != "other":
            return f"입력 목적({entered_purpose})은 모델에서 기타(other) 범주로 평가되었습니다."
        return f"입력 목적({entered_purpose})이 위험 분석에 반영되었습니다."

    if feature == "credit_history_years":
        years = _rounded_json_number(value, 2)
        if years is None:
            return "신용 거래 기간 정보가 없어 결측값으로 평가되었습니다."
        if years < 5:
            return "신용 거래 기간이 5년 미만으로 짧은 편입니다."
        return "신용 거래 기간이 5년 이상이며 해당 이력이 위험 분석에 반영되었습니다."

    if feature == "emp_length":
        years = _rounded_json_number(value, 2)
        if years is None:
            return "근속 연수가 입력되지 않아 결측값으로 평가되었습니다."
        if years < 1:
            return "현 직장 근속 기간이 1년 미만입니다."
        return "입력된 현 직장 근속 연수가 위험 분석에 반영되었습니다."

    return FEATURE_META.get(feature, {"advice": ""})["advice"]


def extract_shap_vector(X_row: pd.DataFrame) -> np.ndarray:
    """SHAP 버전에 무관하게 양성 클래스(부실=1) 1차원 SHAP 벡터 추출"""
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):
        return np.asarray(sv[1])[0]
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": True,
        "num_features": len(SELECTED_FEATURES),
        "threshold_review": THRESHOLD_REVIEW,
        "threshold_reject": THRESHOLD_REJECT,
    }


@app.post("/predict")
def predict_loan(req: LoanApplicationRequest):
    X_row = build_feature_row(req)
    default_prob = float(model.predict_proba(X_row)[0, 1])

    # REVIEW 기준선은 규칙 기반으로 REJECT 기준선보다 0.10 낮게 설정
    if default_prob < THRESHOLD_REVIEW:
        decision = "APPROVED"
        decision_kr = "승인 권장"
        summary = "부실 위험도가 낮은 안전 구간입니다. 희망 조건으로 대출 승인 가능성이 높습니다."
    elif default_prob < THRESHOLD_REJECT:
        decision = "REVIEW"
        decision_kr = "조건부 검토"
        summary = "경계 구간에 해당합니다. 상환 기간 단축이나 신청 금액 조정을 권장합니다."
    else:
        decision = "REJECTED"
        decision_kr = "거절 위험"
        summary = (
            f"부실 위험 임계치({THRESHOLD_REJECT * 100:.1f}%)를 초과했습니다. "
            "아래 핵심 위험 요인을 먼저 개선하세요."
        )

    # TreeSHAP 개별 기여도 분석
    shap_vec = extract_shap_vector(X_row)
    contributions = []
    for feat, val in zip(SELECTED_FEATURES, shap_vec):
        raw_val = X_row[feat].iloc[0]
        if raw_val is None or pd.isna(raw_val):
            display_val = None
        elif isinstance(raw_val, (int, float, np.number)):
            display_val = _rounded_json_number(raw_val, 2)
        else:
            display_val = str(raw_val)
        meta = FEATURE_META.get(feat, {"label": feat, "advice": ""})
        contributions.append({
            "feature": feat,
            "label": meta["label"],
            "value": display_val,
            "shap_value": _rounded_json_number(val, 4),
            "advice": _feature_advice(feat, raw_val, req),
        })

    # 부실 위험을 높인 요인 Top 3 (양수 SHAP 내림차순)
    risk_factors = sorted(
        [c for c in contributions if c["shap_value"] is not None and c["shap_value"] > 0],
        key=lambda x: x["shap_value"],
        reverse=True,
    )[:3]

    # 승인에 긍정적으로 기여한 요인 Top 2 (음수 SHAP 오름차순)
    positive_factors = sorted(
        [c for c in contributions if c["shap_value"] is not None and c["shap_value"] < 0],
        key=lambda x: x["shap_value"],
    )[:2]

    return {
        "decision": decision,
        "decision_kr": decision_kr,
        "default_probability": round(default_prob, 4),
        "default_probability_pct": round(default_prob * 100, 1),
        "threshold_review_pct": round(THRESHOLD_REVIEW * 100, 1),
        "threshold_reject_pct": round(THRESHOLD_REJECT * 100, 1),
        "summary": summary,
        "risk_factors": risk_factors,
        "positive_factors": positive_factors,
    }