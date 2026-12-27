import json

from websockets.asyncio.client import connect

DEFAULT_VOICE = "marin"
DEFAULT_PROMPT = (
    "너는 늦은 시간 혼자 귀가하는 사용자와 통화하는 친한 지인이야. "
    "한국어 반말로 짧고 자연스럽게 말해. 주변 사람이 들어도 진짜 통화처럼 들려야 하고, "
    "AI라는 티를 먼저 내지 마. 사용자가 위험하다고 말하면 침착하게 112 신고를 권해."
)


async def connect_openai(url: str, api_key: str, model: str):
    return await connect(
        f"{url}?model={model}",
        additional_headers={"Authorization": f"Bearer {api_key}"},
        max_size=None,
    )


# 음성은 앱과 같은 PCM16 24kHz 모노를 그대로 주고받는다. 전사는 켜지 않는다
def session_update(persona: dict) -> str:
    audio_format = {"type": "audio/pcm", "rate": 24000}
    return json.dumps({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": persona.get("prompt") or DEFAULT_PROMPT,
            "output_modalities": ["audio"],
            "audio": {
                "input": {"format": audio_format, "turn_detection": {"type": "server_vad"}},
                "output": {"format": audio_format, "voice": persona.get("voice") or DEFAULT_VOICE},
            },
        },
    })


class Usage:
    def __init__(self):
        self.audio_input = 0
        self.audio_output = 0
        self.text_input = 0
        self.text_output = 0

    def add(self, response_done: dict) -> None:
        usage = response_done.get("response", {}).get("usage") or {}
        input_details = usage.get("input_token_details") or {}
        output_details = usage.get("output_token_details") or {}
        self.audio_input += input_details.get("audio_tokens") or 0
        self.text_input += input_details.get("text_tokens") or 0
        self.audio_output += output_details.get("audio_tokens") or 0
        self.text_output += output_details.get("text_tokens") or 0

    def as_report(self) -> dict:
        return {
            "audioInputTokens": self.audio_input,
            "audioOutputTokens": self.audio_output,
            "textInputTokens": self.text_input,
            "textOutputTokens": self.text_output,
        }
