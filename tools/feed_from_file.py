"""WAV 파일을 WebSocket 으로 흘려보내는 개발용 클라이언트.

마이크로만 테스트하면 매번 입력이 달라져서 파라미터를 바꾼 게 나아진 건지
판단할 수 없다. 같은 파일로 반복해야 튜닝이 가능하다.

    uv run python tools/feed_from_file.py sample.wav
    uv run python tools/feed_from_file.py sample.wav --fast
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import websockets  # noqa: E402

from app.util.wav import read_wav_pcm16  # noqa: E402

CHUNK_MS = 100


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws/audio")
    p.add_argument("--broadcast-id", type=int, default=1)
    p.add_argument("--start-offset-ms", type=int, default=0)
    p.add_argument(
        "--fast", action="store_true", help="실시간 속도를 무시하고 최대한 빨리 전송"
    )
    p.add_argument(
        "--wait", type=float, default=30.0, help="전송 후 전사를 기다릴 최대 초"
    )
    args = p.parse_args()

    pcm, sr = read_wav_pcm16(args.wav)
    if sr != 16000:
        raise SystemExit(
            f"16kHz 만 지원합니다 (현재 {sr}Hz). 변환:\n"
            f'  ffmpeg -i "{args.wav}" -ac 1 -ar 16000 -sample_fmt s16 out.wav'
        )

    total_ms = len(pcm) // 2 * 1000 // sr
    print(f"[feed] {args.wav}  {total_ms / 1000:.1f}초  {len(pcm) / 1024:.0f}KB")

    chunk = sr * CHUNK_MS // 1000 * 2

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(
            json.dumps(
                {
                    "broadcastId": args.broadcast_id,
                    "startOffsetMs": args.start_offset_ms,
                    "sampleRate": sr,
                }
            )
        )
        idle = {"last": asyncio.get_running_loop().time()}
        reader = asyncio.create_task(_read(ws, idle))

        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i : i + chunk])
            if not args.fast:
                await asyncio.sleep(CHUNK_MS / 1000)

        # 오디오 끝을 알린다. 서버는 이걸 받고 마지막 발화를 회수한 뒤,
        # 전사가 끝날 때까지 연결을 유지한다.
        await ws.send(json.dumps({"type": "eos"}))

        # 전사는 발화보다 늦게 도착한다. 응답이 조용해질 때까지 기다린다.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + args.wait
        while loop.time() < deadline and loop.time() - idle["last"] < 3.0:
            await asyncio.sleep(0.2)

        await ws.close()
        await reader


async def _read(ws, idle: dict) -> None:
    try:
        async for raw in ws:
            idle["last"] = asyncio.get_running_loop().time()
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
    asyncio.run(main())
