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
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8000 --env-file .env
```

## 테스트
```powershell
pip install -r requirements-dev.txt
pytest
```

## 실제 통화 시험
OpenAI 요금이 나간다. 백엔드와 AI 서버를 켜고, 진행 중인 귀가를 준비한 뒤 실행한다. 이어폰을 쓴다.

```powershell
pip install -r requirements-dev.txt
python tools/talk.py --trip-id 1
```

`access token:`이 나오면 백엔드 로그인 API로 받은 값을 붙여넣는다. 기본 60초 뒤에 끊는다.

## 환경변수
`.env.example`을 `.env`로 복사해 채운다. 실제 값은 커밋하지 않는다.

| 이름 | 설명 |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI API 키 |
| `AI_CALL_TICKET_SECRET` | 백엔드와 같은 값 (32자 이상) |
| `INTERNAL_API_KEY` | 백엔드와 같은 값 (32자 이상) |
| `SPRING_BASE_URL` | 백엔드 주소 (기본 `http://localhost:8080`) |

## 통화 WebSocket
`ws://{서버}/ws/ai-calls/{aiCallSessionId}?ticket={티켓}` (주소와 티켓은 백엔드의 통화 시작 API가 내려준다)

음성은 양방향 모두 **PCM16, 24kHz, 모노**를 바이너리 프레임으로 보낸다. 아래 형식은 프론트와 확정 전이다.

| 방향 | 메시지 | 의미 |
| --- | --- | --- |
| 서버 → 앱 | `{"type":"ready"}` | 이제 음성을 보내면 된다 |
| 서버 → 앱 | `{"type":"interrupt"}` | 사용자가 말을 시작했으니 재생을 멈춘다 |
| 서버 → 앱 | `{"type":"closed","reason":"..."}` | 통화 종료 (`USER_END`, `TIME_LIMIT`, `TRIP_END`, `DISCONNECTED`, `ERROR`) |
| 서버 → 앱 | `{"type":"error","code":"CONTEXT_UNAVAILABLE"}` | 통화를 시작할 수 없다 |
| 앱 → 서버 | `{"type":"end"}` | 통화 끊기 |

티켓이 틀렸거나 만료됐거나 이미 쓴 것이면 접속이 403으로 거절된다.

## 내부 API (백엔드 전용)
`POST /internal/ai-calls/{aiCallSessionId}/close` (헤더 `X-Internal-Key`)

진행 중인 통화를 끊는다. 요청은 `{"reason": "TRIP_END"}`이고 `USER_END`, `TRIP_END`, `DISCONNECTED`를 받는다.
없거나 이미 끝난 통화도 200이다. 통화 목록은 메모리에 두므로 서버 1대를 전제로 한다.

## 데이터
AI 허브 "위급상황 음성/음향" 데이터를 사용한다. 데이터는 레포에 올리지 않는다.
