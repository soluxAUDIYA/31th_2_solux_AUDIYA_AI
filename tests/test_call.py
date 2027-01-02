import asyncio
import base64
import json
import time
import uuid

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.backend import BackendClient
from app.main import TicketRedactor, app
from app.realtime import DEFAULT_PROMPT, build_instructions

SECRET = "t" * 32
INTERNAL_KEY = "i" * 32


def make_ticket(sid=1, secret=SECRET, ttl=60, max_duration=300):
    return jwt.encode(
        {"sub": "1", "sid": sid, "maxDurationSeconds": max_duration,
         "jti": str(uuid.uuid4()), "exp": int(time.time()) + ttl},
        secret, algorithm="HS256")


# OpenAI 대신 정해 둔 이벤트를 돌려주는 가짜 연결
class FakeOpenAI:
    def __init__(self):
        self.sent = []
        self.closed = False
        self.queue = asyncio.Queue()
        self.generating = False  # True면 취소를 받을 때까지 끝나지 않는 응답이 있다

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        if event["type"] == "session.update":
            await self.queue.put({"type": "session.updated"})
        if event["type"] == "input_audio_buffer.append":
            await self.queue.put({"type": "response.output_audio.delta", "delta": event["audio"]})
            await self.queue.put({"type": "response.done", "response": {"usage": {
                "input_token_details": {"audio_tokens": 10, "text_tokens": 1},
                "output_token_details": {"audio_tokens": 20, "text_tokens": 2}}}})

        if event["type"] == "response.cancel":
            if self.generating:
                await self.queue.put({"type": "response.done", "response": {
                    "status_details": {"reason": "client_cancelled"},
                    "usage": {"output_token_details": {"audio_tokens": 7}}}})
            else:
                await self.queue.put({"type": "error", "error": {"code": "response_cancel_not_active"}})

    async def close(self):
        self.closed = True
        await self.queue.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.queue.get()
        if event is None:
            raise StopAsyncIteration
        return json.dumps(event)


class Server:
    def __init__(self):
        self.context_status = 200
        self.reports = []
        self.openai = FakeOpenAI()
        self.drop_openai_after_ready = False

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Internal-Key"] == INTERNAL_KEY
        if request.method == "GET":
            return httpx.Response(self.context_status, json={"data": {
                "userName": "다은", "model": "gpt-realtime", "maxDurationSeconds": 300,
                "persona": {"aiPersonaId": 1, "name": "민지", "prompt": None, "voice": None}, "safety": None}})
        self.reports.append(json.loads(request.content))
        return httpx.Response(200, json={"data": {}})


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("AI_CALL_TICKET_SECRET", SECRET)
    monkeypatch.setenv("INTERNAL_API_KEY", INTERNAL_KEY)
    fake = Server()

    async def connect_realtime(model):
        return fake.openai

    with TestClient(app) as client:
        app.state.backend = BackendClient("http://spring", INTERNAL_KEY, httpx.MockTransport(fake.handle))
        app.state.connect_realtime = connect_realtime
        fake.client = client
        yield fake


def connect(server, ticket, sid=1):
    return server.client.websocket_connect(f"/ws/ai-calls/{sid}?ticket={ticket}")


def wait_report(server):
    for _ in range(100):
        if server.reports:
            return server.reports[0]
        time.sleep(0.02)
    raise AssertionError("종료 보고가 없음")


@pytest.mark.parametrize("ticket", [
    "", "abc", make_ticket(secret="x" * 32), make_ticket(ttl=-1), make_ticket(sid=2)])
def test_bad_ticket_is_rejected(server, ticket):
    with pytest.raises(WebSocketDisconnect):
        with connect(server, ticket):
            pass
    assert server.reports == []


def test_ticket_works_once(server):
    ticket = make_ticket()
    with connect(server, ticket) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_json({"type": "end"})
    with pytest.raises(WebSocketDisconnect):
        with connect(server, ticket):
            pass


def test_audio_is_relayed_and_usage_reported(server):
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(b"\x01\x02")
        assert ws.receive_bytes() == b"\x01\x02"
        time.sleep(0.1)
        ws.send_json({"type": "end"})
        assert ws.receive_json() == {"type": "closed", "reason": "USER_END"}
    assert wait_report(server) == {
        "endReason": "USER_END", "audioInputTokens": 10, "audioOutputTokens": 20,
        "textInputTokens": 1, "textOutputTokens": 2}
    assert server.openai.closed
    session = server.openai.sent[0]["session"]
    assert session["audio"]["output"]["voice"] == "marin"
    assert '"다은"' in session["instructions"]
    assert server.openai.sent[1] == {"type": "response.create"}
    assert server.openai.sent[2]["audio"] == base64.b64encode(b"\x01\x02").decode()


def test_usage_of_unfinished_response_is_reported(server):
    server.openai.generating = True
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_json({"type": "end"})
        assert ws.receive_json() == {"type": "closed", "reason": "USER_END"}
    assert wait_report(server)["audioOutputTokens"] == 7


def test_time_limit(server):
    with connect(server, make_ticket(max_duration=1)) as ws:
        assert ws.receive_json() == {"type": "ready"}
        assert ws.receive_json() == {"type": "closed", "reason": "TIME_LIMIT"}
    assert wait_report(server)["endReason"] == "TIME_LIMIT"
    assert server.openai.closed


def test_app_disconnect(server):
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
    assert wait_report(server)["endReason"] == "DISCONNECTED"
    assert server.openai.closed


def test_openai_disconnect(server):
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.portal.call(server.openai.queue.put, None)
        assert ws.receive_json() == {"type": "closed", "reason": "ERROR"}
    assert wait_report(server)["endReason"] == "ERROR"


@pytest.mark.parametrize("status, reported", [(404, False), (409, False), (500, True)])
def test_context_failure(server, status, reported):
    server.context_status = status
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "error", "code": "CONTEXT_UNAVAILABLE"}
    if reported:
        assert wait_report(server)["endReason"] == "ERROR"
    else:
        assert server.reports == []


def test_report_is_retried():
    calls = []

    def handle(request):
        calls.append(1)
        return httpx.Response(500 if len(calls) < 3 else 200)

    client = BackendClient("http://spring", INTERNAL_KEY, httpx.MockTransport(handle))
    assert asyncio.run(client.complete(1, "USER_END", {}, retry_delay=0))
    assert len(calls) == 3


def test_ticket_is_hidden_in_logs():
    import logging

    record = logging.LogRecord("uvicorn.error", logging.INFO, "", 0, '%s - "WebSocket %s" [accepted]',
                               ("127.0.0.1", "/ws/ai-calls/1?ticket=secret.value"), None)
    TicketRedactor().filter(record)
    assert "secret.value" not in record.getMessage()


def test_persona_is_added_to_default_prompt():
    instructions = build_instructions({"name": "아빠", "prompt": "우리 딸 안전은 내가 책임져"})
    assert instructions.startswith(DEFAULT_PROMPT)
    assert '"아빠"' in instructions
    assert "우리 딸 안전은 내가 책임져" in instructions


def test_user_name_is_added_with_persona():
    instructions = build_instructions({"name": "아빠", "prompt": "우리 딸 안전은 내가 책임져"}, "다은")
    assert instructions.startswith(DEFAULT_PROMPT)
    assert '"다은"' in instructions
    assert '"아빠"' in instructions


def test_default_prompt_without_persona_prompt():
    assert build_instructions({"name": "기본 페르소나", "prompt": None}) == DEFAULT_PROMPT


@pytest.mark.parametrize("name", ["ticket", "%74icket", "tick%65t"])
def test_ticket_is_hidden_in_access_log(name):
    import logging

    from uvicorn.logging import AccessFormatter

    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1", "GET", f"/ws/ai-calls/1?{name}=secret.value&a=1", "1.1", 404), None)
    TicketRedactor().filter(record)
    line = AccessFormatter().format(record)
    assert "secret.value" not in line
    assert "a=1" in line


def test_long_address_does_not_stall_log_filter():
    import logging

    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1", "GET", "/" + "a" * 64000, "1.1", 404), None)
    started = time.perf_counter()
    TicketRedactor().filter(record)
    assert time.perf_counter() - started < 1


def test_failed_response_is_logged_without_message(caplog):
    from app.call import _log_failed_response

    _log_failed_response({"response": {"status": "failed", "status_details": {
        "error": {"type": "insufficient_quota", "code": "quota", "message": "secret detail"}}}})
    assert "insufficient_quota" in caplog.text
    assert "secret detail" not in caplog.text


def close_call(server, sid=1, reason="TRIP_END", key=INTERNAL_KEY):
    headers = {} if key is None else {"X-Internal-Key": key}
    return server.client.post(f"/internal/ai-calls/{sid}/close", json={"reason": reason}, headers=headers)


def test_close_ends_the_call(server):
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
        assert close_call(server).json() == {"closed": True}
        assert ws.receive_json() == {"type": "closed", "reason": "TRIP_END"}
    assert wait_report(server)["endReason"] == "TRIP_END"
    assert server.openai.closed
    assert close_call(server).json() == {"closed": False}


def test_close_while_connecting_never_starts_the_call(server):
    async def never_connects(model):
        await asyncio.Event().wait()

    app.state.connect_realtime = never_connects
    with connect(server, make_ticket()) as ws:
        assert close_call(server, reason="DISCONNECTED").json() == {"closed": True}
        assert ws.receive_json() == {"type": "closed", "reason": "DISCONNECTED"}
    assert wait_report(server)["endReason"] == "DISCONNECTED"
    assert server.openai.sent == []


def test_close_only_ends_the_requested_call(server):
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "ready"}
        assert close_call(server, sid=2).json() == {"closed": False}
        ws.send_json({"type": "end"})
        assert ws.receive_json() == {"type": "closed", "reason": "USER_END"}


@pytest.mark.parametrize("key", [None, "", "x" * 32])
def test_close_requires_internal_key(server, key):
    assert close_call(server, key=key).status_code == 401


def test_close_rejects_unknown_reason(server):
    assert close_call(server, reason="TIME_LIMIT").status_code == 422


def test_close_just_as_setup_finishes_never_starts_the_call(server):
    send = server.openai.send

    # session.updated를 돌려주기 직전에 종료 요청이 오게 한다
    async def close_then_send(raw):
        if json.loads(raw)["type"] == "session.update":
            app.state.calls.close(1, "TRIP_END")
        await send(raw)

    server.openai.send = close_then_send
    with connect(server, make_ticket()) as ws:
        assert ws.receive_json() == {"type": "closed", "reason": "TRIP_END"}
    assert wait_report(server)["endReason"] == "TRIP_END"
    assert {"type": "response.create"} not in server.openai.sent
