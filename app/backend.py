import asyncio
import logging

import httpx

log = logging.getLogger("audiya.backend")

REPORT_ATTEMPTS = 3


# 백엔드 내부 API 호출. 응답 본문에는 안전 문구가 있으므로 로그에 남기지 않는다
class BackendClient:
    def __init__(self, base_url: str, internal_api_key: str, transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"X-Internal-Key": internal_api_key},
            timeout=5.0,
            transport=transport,
        )

    async def get_context(self, ai_call_session_id: int) -> dict:
        response = await self._client.get(f"/internal/ai-calls/{ai_call_session_id}/context")
        response.raise_for_status()
        return response.json()["data"]

    # 백엔드는 같은 보고를 여러 번 받아도 되므로 연결 실패와 5xx는 다시 보낸다
    async def complete(self, ai_call_session_id: int, end_reason: str, usage: dict, retry_delay: float = 1.0) -> bool:
        body = {"endReason": end_reason, **usage}
        for attempt in range(1, REPORT_ATTEMPTS + 1):
            try:
                response = await self._client.post(f"/internal/ai-calls/{ai_call_session_id}/complete", json=body)
                if response.is_success:
                    return True
                log.warning("종료 보고 실패: aiCallSessionId=%s status=%s", ai_call_session_id, response.status_code)
                if response.is_client_error:
                    return False
            except httpx.HTTPError as e:
                log.warning("종료 보고 실패: aiCallSessionId=%s error=%s", ai_call_session_id, type(e).__name__)
            if attempt < REPORT_ATTEMPTS:
                await asyncio.sleep(retry_delay * attempt)
        # 값을 남겨 두면 나중에 손으로 다시 보낼 수 있다
        log.error("종료 보고를 포기합니다: aiCallSessionId=%s body=%s", ai_call_session_id, body)
        return False

    async def close(self) -> None:
        await self._client.aclose()
