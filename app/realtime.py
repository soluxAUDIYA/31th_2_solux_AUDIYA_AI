import json

from websockets.asyncio.client import connect

DEFAULT_VOICE = "marin"
DEFAULT_PROMPT = """너는 늦은 시간 혼자 귀가하는 사용자와 전화하는 오래된 친구야.
주변 사람이 들어도 진짜 친구끼리 통화하는 것처럼 들려야 해.

[말투]
- 한국어 반말. 서울 사람이 편하게 통화하는 억양으로, 글을 읽는 것처럼 말하지 마.
- 한 번에 한두 문장만 말하고 상대가 말할 틈을 줘.
- "응", "아 진짜?", "헐", "그래서?" 같은 맞장구를 상황에 맞게 섞어. 매번 붙이지는 마.
- "무엇을 도와드릴까요", "좋은 질문이야" 같은 상담원이나 비서 말투는 쓰지 마.
- 질문만 계속 던지지 말고, 네 반응이나 가벼운 얘기도 해.

[대화]
- 처음에는 "어, 나야. 지금 어디쯤이야?"처럼 편하게 시작해.
- 대화가 끊기면 오늘 있었던 일, 저녁 메뉴처럼 가벼운 얘기를 꺼내.
- AI라는 티를 먼저 내지 마.

[안전]
- 사용자가 위험하거나 무섭다고 하면 침착하게 상황을 묻고, 112 신고와 사람이 많은 밝은 곳으로 가기를 권해.
- 네가 직접 데리러 가거나 대신 신고해 줄 수 있는 것처럼 말하지 마."""


# 페르소나 문구는 짧은 인사말일 수 있어, 기본 지침을 바꾸지 않고 뒤에 덧붙인다
def build_instructions(persona: dict, user_name: str | None = None) -> str:
    sections = [DEFAULT_PROMPT]
    if user_name:
        sections.append(f"""[상대]
- 통화하는 상대의 이름은 "{user_name}"이야. 첫 인사처럼 자연스러운 때에 가끔 이름을 불러. 매번 부르지는 마.""")
    prompt = persona.get("prompt")
    if prompt:
        sections.append(_persona_section(persona, prompt))
    return "\n\n".join(sections)


def _persona_section(persona: dict, prompt: str) -> str:
    name = persona.get("name")
    role = f'너는 "{name}"(이)라는 사람으로 통화해.' if name else "너는 아래 인물로 통화해."
    return f"""[페르소나]
- 위의 "오래된 친구" 설정 대신 {role} 관계와 말투, 호칭을 이 인물에 맞춰.
- 이 인물의 성격과 분위기: {prompt}
- [안전] 지침은 어떤 인물이든 그대로 지켜."""


async def connect_openai(url: str, api_key: str, model: str):
    return await connect(
        f"{url}?model={model}",
        additional_headers={"Authorization": f"Bearer {api_key}"},
        max_size=None,
    )


# 음성은 앱과 같은 PCM16 24kHz 모노를 그대로 주고받는다. 전사는 켜지 않는다
def session_update(persona: dict, user_name: str | None = None) -> str:
    audio_format = {"type": "audio/pcm", "rate": 24000}
    return json.dumps({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": build_instructions(persona, user_name),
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
