import asyncio
import base64
import contextlib
import json
import logging

import httpx
from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from app.backend import BackendClient
from app.realtime import Usage, session_update
from app.ticket import Ticket

log = logging.getLogger("audiya.call")

SETUP_TIMEOUT_SECONDS = 10
# 통화를 끝낸 뒤 마지막 응답의 사용량을 기다리는 최대 시간
USAGE_DRAIN_TIMEOUT_SECONDS = 2


# 진행 중인 통화 목록. 백엔드의 종료 요청을 해당 통화에 전달한다
# 메모리에 두므로 서버를 여러 대로 늘리면 요청이 통화를 가진 서버로 가도록 바꿔야 한다
class ActiveCalls:
    def __init__(self):
        self._stops: dict[int, asyncio.Future[str]] = {}

    def add(self, session_id: int) -> asyncio.Future[str]:
        stop = asyncio.get_running_loop().create_future()
        self._stops[session_id] = stop
        return stop

    def remove(self, session_id: int, stop: asyncio.Future[str]) -> None:
        if self._stops.get(session_id) is stop:
            del self._stops[session_id]

    # 진행 중인 통화가 없거나 이미 종료를 요청했으면 False
    def close(self, session_id: int, reason: str) -> bool:
        stop = self._stops.get(session_id)
        if stop is None or stop.done():
            return False
        stop.set_result(reason)
        return True


# 통화 한 건: 설정 조회 -> OpenAI 연결 -> 음성 중계 -> 종료 보고
# 음성, 전사, 페르소나 프롬프트, 안전 설정은 로그에 남기지 않는다
async def run_call(app_ws: WebSocket, ticket: Ticket, backend: BackendClient, connect_realtime,
                   calls: ActiveCalls) -> None:
    session_id = ticket.ai_call_session_id
    # 연결을 준비하는 중에 온 종료 요청도 받을 수 있게 가장 먼저 등록한다
    stop = calls.add(session_id)
    usage = Usage()
    reason = "ERROR"
    openai_ws = None
    context_failed = False
    report = True

    async def talk() -> str:
        nonlocal openai_ws, context_failed, report
        try:
            context = await backend.get_context(session_id)
        except (httpx.HTTPError, KeyError, ValueError) as e:
            status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
            log.warning("통화 설정 조회 실패: aiCallSessionId=%s status=%s", session_id, status)
            context_failed = True
            # 이미 끝났거나 없는 통화는 보고하지 않는다
            report = status not in (404, 409)
            return "ERROR"

        async with asyncio.timeout(SETUP_TIMEOUT_SECONDS):
            openai_ws = await connect_realtime(context["model"])
            await openai_ws.send(session_update(context["persona"], context.get("userName")))
            await _wait_session_updated(openai_ws)
            # 준비가 끝나는 순간에 온 종료 요청은 취소가 닿기 전이므로 직접 확인한다
            if stop.done():
                return stop.result()
            # 전화를 받은 것처럼 AI가 먼저 말한다
            await openai_ws.send(json.dumps({"type": "response.create"}))
        await app_ws.send_json({"type": "ready"})

        limit = min(ticket.max_duration_seconds, context["maxDurationSeconds"])
        return await _relay(app_ws, openai_ws, usage, limit)

    talking = asyncio.create_task(talk())
    try:
        # 통화가 스스로 끝나거나 종료 요청이 올 때까지 기다린다
        await asyncio.wait([talking, stop], return_when=asyncio.FIRST_COMPLETED)
        reason = talking.result() if talking.done() else stop.result()
    except WebSocketDisconnect:
        reason = "DISCONNECTED"
    except Exception as e:
        # 예외 메시지에는 주고받은 내용이 섞일 수 있어 종류만 남긴다
        log.warning("통화 중 오류: aiCallSessionId=%s error=%s", session_id, type(e).__name__)
    finally:
        talking.cancel()
        await asyncio.gather(talking, return_exceptions=True)
        calls.remove(session_id, stop)
        # 앱은 바로 끊고, 사용량은 그 뒤에 마저 모은다
        if context_failed:
            await _finish_app(app_ws, {"type": "error", "code": "CONTEXT_UNAVAILABLE"})
        else:
            await _finish_app(app_ws, {"type": "closed", "reason": reason})
        if openai_ws is not None:
            await _drain_usage(openai_ws, usage)
            await openai_ws.close()
        if report:
            await backend.complete(session_id, reason, usage.as_report())


async def _wait_session_updated(openai_ws) -> None:
    async for raw in openai_ws:
        event = json.loads(raw)
        if event.get("type") == "session.updated":
            return
        if event.get("type") == "error":
            _log_openai_error(event)
            break
    raise RuntimeError("session setup failed")


# 양방향 중계를 하다가 어느 한쪽이 끝나거나 시간이 다 되면 종료 사유를 돌려준다
async def _relay(app_ws: WebSocket, openai_ws, usage: Usage, limit_seconds: int) -> str:
    tasks = [
        asyncio.create_task(_app_to_openai(app_ws, openai_ws)),
        asyncio.create_task(_openai_to_app(openai_ws, app_ws, usage)),
    ]
    try:
        done, _ = await asyncio.wait(tasks, timeout=limit_seconds, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            return "TIME_LIMIT"
        # 앱이 보낸 종료 신호를 OpenAI 쪽 오류보다 먼저 본다
        finished = tasks[0] if tasks[0] in done else tasks[1]
        return finished.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _app_to_openai(app_ws: WebSocket, openai_ws) -> str:
    while True:
        message = await app_ws.receive()
        if message["type"] == "websocket.disconnect":
            return "DISCONNECTED"
        audio = message.get("bytes")
        if audio:
            try:
                await openai_ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(audio).decode("ascii"),
                }))
            except ConnectionClosed:
                return "ERROR"
        elif _is_end(message.get("text")):
            return "USER_END"


async def _openai_to_app(openai_ws, app_ws: WebSocket, usage: Usage) -> str:
    try:
        async for raw in openai_ws:
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "response.output_audio.delta":
                await app_ws.send_bytes(base64.b64decode(event["delta"]))
            elif kind == "input_audio_buffer.speech_started":
                # 사용자가 말을 끊었으므로 앱은 재생 중인 소리를 멈춘다
                await app_ws.send_json({"type": "interrupt"})
            elif kind == "response.done":
                usage.add(event)
                _log_failed_response(event)
            elif kind == "error":
                _log_openai_error(event)
    except ConnectionClosed:
        pass
    except (WebSocketDisconnect, RuntimeError):
        return "DISCONNECTED"
    # 앱보다 OpenAI가 먼저 끊으면 정상 종료가 아니다
    return "ERROR"


# 생성 중인 응답을 취소하고, 아직 읽지 않은 response.done의 토큰을 더한다
# 이벤트는 순서대로 오므로, 취소에 대한 답이 오면 그 앞의 이벤트는 모두 읽은 것이다
async def _drain_usage(openai_ws, usage: Usage) -> None:
    try:
        async with asyncio.timeout(USAGE_DRAIN_TIMEOUT_SECONDS):
            # OpenAI가 이미 끊었어도 받아 둔 이벤트는 읽는다
            with contextlib.suppress(ConnectionClosed):
                await openai_ws.send(json.dumps({"type": "response.cancel"}))
            async for raw in openai_ws:
                event = json.loads(raw)
                if event.get("type") == "response.done":
                    usage.add(event)
                    details = (event.get("response") or {}).get("status_details") or {}
                    if details.get("reason") == "client_cancelled":
                        return
                elif (event.get("type") == "error"
                      and (event.get("error") or {}).get("code") == "response_cancel_not_active"):
                    return
    except (TimeoutError, ConnectionClosed, ValueError):
        pass


def _is_end(text: str | None) -> bool:
    try:
        return json.loads(text or "")["type"] == "end"
    except (ValueError, TypeError, KeyError):
        return False


def _log_openai_error(event: dict) -> None:
    error = event.get("error") or {}
    log.warning("OpenAI 오류: type=%s code=%s", error.get("type"), error.get("code"))


# 한도 초과 등으로 응답 생성에 실패하면 error가 아니라 response.done으로 온다
def _log_failed_response(event: dict) -> None:
    response = event.get("response") or {}
    if response.get("status") == "failed":
        _log_openai_error(response.get("status_details") or {})


# 앱이 이미 끊었으면 아무것도 하지 않는다
async def _finish_app(app_ws: WebSocket, message: dict) -> None:
    try:
        await app_ws.send_json(message)
        await app_ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass
