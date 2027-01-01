import time
from dataclasses import dataclass

import jwt


@dataclass(frozen=True)
class Ticket:
    ai_call_session_id: int
    max_duration_seconds: int


class TicketError(Exception):
    pass


# 백엔드(AiCallTicketProvider)가 발급한 통화 티켓을 검증한다. 티켓은 한 번만 쓸 수 있다
# 사용한 티켓은 메모리에 기억하므로, 서버를 여러 대로 늘리면 Redis 같은 공용 저장소로 옮겨야 한다
class TicketVerifier:
    def __init__(self, secret: str):
        self._secret = secret
        self._used: dict[str, float] = {}

    def verify(self, token: str, ai_call_session_id: int) -> Ticket:
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],
                options={"require": ["exp", "sub", "jti", "sid", "maxDurationSeconds"]},
            )
        except jwt.PyJWTError as e:
            raise TicketError("invalid") from e
        if claims["sid"] != ai_call_session_id:
            raise TicketError("session mismatch")

        now = time.time()
        self._used = {jti: exp for jti, exp in self._used.items() if exp > now}
        if claims["jti"] in self._used:
            raise TicketError("already used")
        self._used[claims["jti"]] = claims["exp"]
        return Ticket(ai_call_session_id, int(claims["maxDurationSeconds"]))
