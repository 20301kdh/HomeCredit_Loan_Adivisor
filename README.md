# Lending Club Loan Advisor (AI 대출 승인 사전 진단기)

Lending Club 대출 데이터(`accepted_2007_to_2018Q4.csv.gz`)를 활용해 차주의 신청 조건별 부실 위험을 예측하고, **TreeSHAP 기반 핵심 위험·긍정 기여 요인 및 개선 가이드**를 실시간으로 제공하는 풀스택 프로젝트입니다.

- **Modeling / XAI:** Python, LightGBM, XGBoost, Random Forest, MLP, Scikit-learn, SHAP
- **Backend:** FastAPI, Uvicorn
- **Mobile Client:** Android Studio (Java), Retrofit2

---

## 주요 기능

- **부실 위험도 예측:** 대출 금액, 상환 기간, 연소득, DTI, FICO 점수 등 입력값을 바탕으로 부실 확률(%) 및 판정(`승인 권장` / `조건부 검토` / `대출 거절`) 반환
- **설명 가능한 AI (TreeSHAP):** 단순 승인·거절 통보가 아니라 거절 사유가 된 상위 위험 요인과 긍정 기여 요인을 수치로 제시
- **조건 개선 시뮬레이션 (Android 앱):** 제안된 가이드에 따라 상환 기간, 금액, 목적 등을 수정해 재분석 결과 즉시 확인

---

## 주요 방법론 및 설계 근거

프로젝트 전반에 적용한 주요 전처리·모델링·검증 결정 사항과 그 근거는 다음과 같습니다.

### 1. 데이터 및 피처 설계
- **데이터셋:** `accepted_2007_to_2018Q4.csv.gz` (약 134.2만 건 규모)
- **`verification_status` 피처 제외 근거:** 소득 검증 상태별 부도율(`Not Verified` 14.67%, `Source Verified` 20.95%, `Verified` 23.85%)에서 나타나는 역설적 패턴은 차주 자체의 신용도보다 대출 심사 운영·정책적 편향(고위험군에 대한 사후 검증 집중 등)이 반영된 결과로 판단하여 제외했습니다.
- **결측치 처리 이원화:** 학습 단계에서는 LightGBM 등의 결측 분기 특성을 살리기 위해 `NaN`을 보존하고, 실시간 서빙 단계(`is_serving=True`)에서는 API 입력의 안정적 처리를 위해 null 허용 필드 등에 대한 보정 로직을 적용했습니다.
- **범주형 정규화:** `home_ownership`, `purpose` 등의 희소·비표준 범주를 일관된 규칙으로 정규화하여 학습·서빙 간 분포 불일치를 방지했습니다.

### 2. 모델 선정 및 성능·효율성 근거
- **Baseline LightGBM 성능:** Dev Set 내부 8:2 분할 기준 **ROC-AUC `0.71378`**
- **4종 모델 교차 검증(CV) 실행 시간 비교:**
  - **LightGBM:** `17.9s`
  - **MLP:** `26.8s`
  - **Random Forest:** `36.8s`
  - **XGBoost:** `47.7s`
- **최종 모델 채택 이유:** 예측 성능뿐만 아니라 XGBoost 대비 **약 2.7배 빠른 학습 속도**(`17.9s` vs `47.7s`)와 **TreeSHAP 기반 빠른 실시간 추론·설명 가능성**을 고려해 LightGBM을 최종 서빙 모델로 채택했습니다.

### 3. 의사결정 기준 및 검증 한계
- **판정 체계 통일:** 예측 확률과 임계값을 기준으로 **`승인 권장` / `조건부 검토` / `대출 거절`** 3단계로 일관되게 판정합니다.
- **검증 한계(Out-of-Time 미수행):** 2007~2018년 데이터를 무작위 계층 분할(Stratified Split)로 검증하여 시기별 분포 변화를 점검하는 Out-of-Time(OOT) 검증을 수행하지 못했다는 한계가 있으며, 향후 시계열 분할 검증을 병행할 필요가 있습니다.

---

## 구성 및 데이터 배치

- 원본 데이터: `backend/data/accepted_2007_to_2018Q4.csv.gz`
- 전처리 산출물: `backend/data/accepted_clean.pkl`
- API 모델 아티팩트: `backend/models/loan_default_model.joblib`
- API 진입점: `backend/main.py`

> 원본 CSV는 전처리 및 학습에 필요합니다. `accepted_clean.pkl`은 `preprocess.py`가 생성하며, `train.py`가 학습 입력으로 사용합니다. API만 실행하려면 학습된 `loan_default_model.joblib`이 필요합니다. 데이터와 모델 파일은 용량 문제로 Git에 포함되어 있지 않을 수 있으므로 실행 전에 위 경로에 준비해야 합니다.

---

## 환경 설치 및 실행

### 1. 백엔드 가상환경 설치
현재 백엔드 가상환경(Python 3.14.3) 기준, PowerShell에서 저장소 루트 기준으로 실행합니다.

```powershell
py -3.14 -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
