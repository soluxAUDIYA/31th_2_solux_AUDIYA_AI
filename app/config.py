import os
from dataclasses import dataclass

MIN_SECRET_LENGTH = 32


@dataclass(frozen=True)
class Config:
    openai_api_key: str
    ticket_secret: str
    internal_api_key: str
    spring_base_url: str
    realtime_url: str


# 값이 없거나 짧으면 서버를 시작하지 않는다
def load_config() -> Config:
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    ticket_secret = os.getenv("AI_CALL_TICKET_SECRET", "")
    internal_api_key = os.getenv("INTERNAL_API_KEY", "")
    if not openai_api_key:
        raise RuntimeError("환경변수 OPENAI_API_KEY를 설정해 주세요.")
    if len(ticket_secret) < MIN_SECRET_LENGTH:
        raise RuntimeError("환경변수 AI_CALL_TICKET_SECRET을 32자 이상으로 설정해 주세요.")
    if len(internal_api_key) < MIN_SECRET_LENGTH:
        raise RuntimeError("환경변수 INTERNAL_API_KEY를 32자 이상으로 설정해 주세요.")
    return Config(
        openai_api_key=openai_api_key,
        ticket_secret=ticket_secret,
        internal_api_key=internal_api_key,
        spring_base_url=os.getenv("SPRING_BASE_URL", "http://localhost:8080").rstrip("/"),
        realtime_url=os.getenv("OPENAI_REALTIME_URL", "wss://api.openai.com/v1/realtime"),
    )
