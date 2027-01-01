import hmac
import logging
import re
from contextlib import asynccontextmanager
from functools import partial
from typing import Literal
from urllib.parse import unquote_plus

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket
from pydantic import BaseModel

from app.backend import BackendClient
from app.call import ActiveCalls, run_call
from app.config import load_config
from app.realtime import connect_openai
from app.ticket import TicketError, TicketVerifier


# 접속 주소의 티켓이 서버 로그에 남지 않게 가린다
class TicketRedactor(logging.Filter):
    # 이름은 구분자 바로 뒤에서만 찾는다. 글자마다 다시 찾으면 긴 주소에서 서버가 멈춘다
    PARAMETER = re.compile(r"(?<![^?&=\s\"])([^?&=\s\"]+)=([^&\s\"]+)")

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn 접속 로그 포맷터가 args를 풀어 쓰므로, args의 개수와 순서는 그대로 두고 문자열만 바꾼다
        if isinstance(record.args, tuple):
            record.args = tuple(self._redact(arg) if isinstance(arg, str) else arg for arg in record.args)
        # 문구 자체에 티켓이 적힌 경우
        message = record.getMessage()
        redacted = self._redact(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True

    # 이름이 %74icket처럼 인코딩돼 있어도 서버는 ticket으로 읽으므로, 풀어서 비교한다
    def _redact(self, text: str) -> str:
        return self.PARAMETER.sub(
            lambda m: f"{m[1]}=***" if unquote_plus(m[1]) == "ticket" else m[0], text)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    for name in ("uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).addFilter(TicketRedactor())
    app.state.tickets = TicketVerifier(config.ticket_secret)
    app.state.internal_api_key = config.internal_api_key
    app.state.calls = ActiveCalls()
    app.state.backend = BackendClient(config.spring_base_url, config.internal_api_key)
    app.state.connect_realtime = partial(connect_openai, config.realtime_url, config.openai_api_key)
    yield
    await app.state.backend.close()


app = FastAPI(title="AUDIYA AI Server", lifespan=lifespan)


# 서버가 살아 있는지 확인
@app.get("/health")
def health():
    return {"status": "ok"}


# /internal/** 은 백엔드만 호출한다
def verify_internal_key(request: Request, x_internal_key: str = Header("")) -> None:
    # 비교 시간으로 키를 추측할 수 없게 compare_digest를 쓴다
    if not hmac.compare_digest(x_internal_key.encode(), request.app.state.internal_api_key.encode()):
        raise HTTPException(status_code=401)


class CloseRequest(BaseModel):
    reason: Literal["USER_END", "TRIP_END", "DISCONNECTED"]


# 통화 강제 종료. 없거나 이미 끝난 통화도 200 (백엔드가 여러 번 불러도 된다)
@app.post("/internal/ai-calls/{ai_call_session_id}/close", dependencies=[Depends(verify_internal_key)])
async def close_call(ai_call_session_id: int, body: CloseRequest, request: Request):
    return {"closed": request.app.state.calls.close(ai_call_session_id, body.reason)}


# 앱은 백엔드가 준 wsUrl에 ?ticket=을 붙여 접속한다
@app.websocket("/ws/ai-calls/{ai_call_session_id}")
async def ai_call(websocket: WebSocket, ai_call_session_id: int, ticket: str = ""):
    try:
        verified = websocket.app.state.tickets.verify(ticket, ai_call_session_id)
    except TicketError:
        # 수락 전에 닫으면 접속이 403으로 거절된다
        await websocket.close(code=1008)
        return
    await websocket.accept()
    await run_call(websocket, verified, websocket.app.state.backend,
                   websocket.app.state.connect_realtime, websocket.app.state.calls)
