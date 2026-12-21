# Lending Club Loan Advisor

Lending Club 대출 데이터를 이용해 신청 조건의 부실 위험을 예측하고 주요 기여 요인을 반환하는 FastAPI 백엔드입니다. 데이터는 HomeCreditDefaultRisk가 아니라 Lending Club의 `accepted_2007_to_2018Q4.csv.gz`입니다.

## 구성 및 데이터 배치

- 원본 데이터: `backend/data/accepted_2007_to_2018Q4.csv.gz`
- 전처리 산출물: `backend/data/accepted_clean.pkl`
- API 모델 아티팩트: `backend/models/loan_default_model.joblib`
- API 진입점: `backend/main.py`

원본 CSV는 전처리 및 학습에 필요합니다. `accepted_clean.pkl`은 `preprocess.py`가 생성하며, `train.py`가 학습 입력으로 사용합니다. API만 실행하려면 학습된 `loan_default_model.joblib`이 필요합니다. 데이터와 모델 파일은 Git에 포함되어 있지 않을 수 있으므로 실행 전에 위 경로에 준비해야 합니다.

## 환경 설치

현재 백엔드 가상환경에서 확인한 Python 3.14.3 및 패키지 버전을 기준으로 합니다. PowerShell에서 저장소 루트 기준:

```powershell
py -3.14 -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

## 전처리 및 학습

원본 CSV를 배치한 다음 백엔드 디렉터리에서 순서대로 실행합니다. 전체 원본을 처리하고 학습하므로 상당한 시간과 메모리가 필요할 수 있습니다.

```powershell
Set-Location backend
python preprocess.py
python train.py
```

## API 서버 실행

`backend\models\loan_default_model.joblib`이 준비된 상태에서:

```powershell
Set-Location backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

서버를 실행한 뒤 다음 요청으로 상태를 확인합니다.

```powershell
curl.exe http://127.0.0.1:8000/health
```

정상 상태에서는 모델 로드 여부, 입력 피처 수, REVIEW 및 REJECT 임계값을 JSON으로 반환합니다.

## 예측 요청 예시

`open_acc`와 `acc_open_past_24mths`는 `total_acc`보다 클 수 없습니다.

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"loan_amnt":15000,"term":36,"annual_inc":65000,"dti":18.5,"fico_score":680,"emp_length":2,"home_ownership":"RENT","purpose":"debt_consolidation","revol_util":68,"inq_last_6mths":2,"delinq_2yrs":0,"open_acc":12,"total_acc":22,"acc_open_past_24mths":6,"mort_acc":0,"pub_rec":0,"credit_history_years":8}'
```

요청 응답에는 `decision`, 부실 확률, 요약, 위험·긍정 기여 요인이 포함됩니다. `emp_length`와 `pub_rec`는 `null`을 허용합니다. `pub_rec`는 현재 모델 입력 피처로 사용되지 않습니다.
