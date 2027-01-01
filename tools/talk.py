"""PC 마이크로 AI 통화를 시험하는 도구. 앱 대신 백엔드에 통화를 만들고 AI 서버에 접속한다.

    python tools/talk.py --trip-id 1

access token은 실행한 뒤에 붙여넣는다. (화면에 보이지 않는다)
스피커 소리가 마이크로 들어가면 AI가 자기 말에 끊기므로 이어폰을 쓴다.
"""
import argparse
import asyncio
import getpass
import json
import os
import sys
import threading

import httpx
import sounddevice as sd
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

SAMPLE_RATE = 24000
BLOCK_FRAMES = 2400  # 0.1초
CLOSE_WAIT_SECONDS = 5  # 끊은 뒤 서버의 closed를 기다리는 최대 시간


# 받은 AI 음성을 모아 두고 스피커가 가져간다
class Speaker:
    def __init__(self):
        self._buffer = bytearray()
        self._lock = threading.Lock()

    def add(self, audio: bytes) -> None:
        with self._lock:
            self._buffer.extend(audio)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def callback(self, outdata, frames, time, status) -> None:
        size = len(outdata)
        with self._lock:
            chunk = bytes(self._buffer[:size])
            del self._buffer[:size]
        outdata[:] = chunk.ljust(size, b"\x00")


def start_call(spring_url: str, token: str, trip_id: int) -> dict:
    response = httpx.post(f"{spring_url}/ai-calls", json={"tripId": trip_id},
                          headers={"Authorization": f"Bearer {token}"}, timeout=10)
    if not response.is_success:
        sys.exit(f"통화 시작 실패: {response.status_code} {response.text}")
    return response.json()["data"]


async def talk(url: str, seconds: int) -> None:
    loop = asyncio.get_running_loop()
    microphone: asyncio.Queue[bytes] = asyncio.Queue()
    speaker = Speaker()
    hang_up = asyncio.Event()
    ready = asyncio.Event()

    def on_microphone(indata, frames, time, status):
        loop.call_soon_threadsafe(microphone.put_nowait, bytes(indata))

    def wait_for_enter():
        # input()은 기다리는 중에 프로그램이 끝나면 비정상 종료하므로 os.read를 쓴다
        if os.read(sys.stdin.fileno(), 1024):
            loop.call_soon_threadsafe(hang_up.set)

    async with connect(url, max_size=None, close_timeout=CLOSE_WAIT_SECONDS) as ws:
        async def send():
            await ready.wait()
            while True:
                await ws.send(await microphone.get())

        async def receive():
            async for message in ws:
                if isinstance(message, bytes):
                    speaker.add(message)
                    continue
                event = json.loads(message)
                print("<-", message)
                if event["type"] == "ready":
                    ready.set()
                elif event["type"] == "interrupt":
                    speaker.clear()
                elif event["type"] in ("closed", "error"):
                    return

        async def end(sending: asyncio.Task):
            try:
                await asyncio.wait_for(hang_up.wait(), seconds)
            except TimeoutError:
                print(f"{seconds}초가 지나 끊습니다.")
            # 서버가 답하지 않아도 마이크 전송은 바로 멈추고 정해진 시간 뒤에 끊는다
            sending.cancel()
            try:
                await asyncio.wait_for(ws.send(json.dumps({"type": "end"})), CLOSE_WAIT_SECONDS)
                await asyncio.sleep(CLOSE_WAIT_SECONDS)
            except (TimeoutError, ConnectionClosed):
                pass
            await ws.close()

        audio = {"samplerate": SAMPLE_RATE, "channels": 1, "dtype": "int16", "blocksize": BLOCK_FRAMES}
        with sd.RawInputStream(callback=on_microphone, **audio), sd.RawOutputStream(callback=speaker.callback, **audio):
            print(f"통화 중입니다. Enter를 누르면 끊습니다. (최대 {seconds}초)")
            threading.Thread(target=wait_for_enter, daemon=True).start()
            sending = asyncio.create_task(send())
            tasks = [sending, asyncio.create_task(end(sending))]
            try:
                await receive()
            except ConnectionClosed:
                print("서버가 연결을 끊었습니다.")
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 통화 테스트")
    parser.add_argument("--trip-id", type=int, required=True, help="진행 중(IN_PROGRESS)인 귀가 ID")
    parser.add_argument("--seconds", type=int, default=60, help="이 시간이 지나면 끊는다 (과금 방지)")
    parser.add_argument("--spring", default="http://localhost:8080", help="백엔드 주소")
    args = parser.parse_args()

    token = os.getenv("ACCESS_TOKEN") or getpass.getpass("access token: ")
    call = start_call(args.spring.rstrip("/"), token.strip(), args.trip_id)
    print(f"aiCallSessionId={call['aiCallSessionId']}")
    asyncio.run(talk(f"{call['wsUrl']}?ticket={call['ticket']}", args.seconds))


if __name__ == "__main__":
    main()
