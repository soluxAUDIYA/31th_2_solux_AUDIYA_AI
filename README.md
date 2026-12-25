# 어디야(AUDIYA) AI 서버

AI 가상통화 음성 중계와 비명 감지를 담당하는 FastAPI 서버

## 구조
- `app/`: FastAPI 서버
- `training/`: 비명 감지 모델 전처리, 학습, 평가

## 실행
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## 환경변수
`.env.example` 참고. 실제 값은 커밋하지 않는다.

## 데이터
AI 허브 "위급상황 음성/음향" 데이터를 사용한다. 데이터는 레포에 올리지 않는다.
