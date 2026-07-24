"""로컬 마이크를 WebSocket 으로 흘려보내는 개발용 클라이언트.

나중에 Electron 이 같은 프로토콜로 붙으면 서버 코드는 바뀌지 않는다.

    uv run python tools/feed_from_mic.py
    uv run python tools/feed_from_mic.py --list   (입력 장치 목록)
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd  # noqa: E402
import websockets  # noqa: E402

SAMPLE_RATE = 16000
BLOCK = 1600  # 100ms


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws/audio")
    p.add_argument("--broadcast-id", type=int, default=1)
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if args.list:
        print(sd.query_devices())
        return

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[bytes] = asyncio.Queue()

    def on_audio(indata, frames, time_info, status) -> None:
        # 별도 스레드에서 호출되므로 루프로 안전하게 넘긴다
        if status:
            print(f"[mic] {status}", file=sys.stderr)
        loop.call_soon_threadsafe(q.put_nowait, bytes(indata))

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(
            json.dumps(
                {
                    "broadcastId": args.broadcast_id,
                    "startOffsetMs": 0,
                    "sampleRate": SAMPLE_RATE,
                }
            )
        )
        reader = asyncio.create_task(_read(ws))

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK,
            device=args.device,
            channels=1,
            dtype="int16",
            callback=on_audio,
        ):
            print("[mic] 녹음 중... Ctrl+C 로 종료")
            try:
                while True:
                    await ws.send(await q.get())
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass

        await ws.close()
        await reader


async def _read(ws) -> None:
    try:
        async for raw in ws:
            m = json.loads(raw)
            if m.get("type") == "utterance":
                print(
                    f"  #{m['seq']:>3}  {m['startMs'] / 1000:8.2f}s ~"
                    f"{m['endMs'] / 1000:8.2f}s  ({m['durationMs'] / 1000:5.2f}s, "
                    f"{m['reason']})"
                )
            elif m.get("type") == "transcript":
                if m.get("error"):
                    print(f"  #{m['seq']:>3}  [전사 실패] {m['error'][:80]}")
                else:
                    print(f"  #{m['seq']:>3}  ({m['latencyMs']}ms) \"{m['text']}\"")
    except websockets.ConnectionClosed:
        pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[mic] 종료")
