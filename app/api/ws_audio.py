import asyncio
import json
import logging
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.pipeline.segmenter import Segmenter
from app.schemas import Handshake, Transcript, Utterance
from app.util.wav import pcm16_to_wav

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/audio")
async def ws_audio(ws: WebSocket) -> None:
    """오디오 수신 엔드포인트.

    로직을 여기 두지 않는다. 연결 수락과 핸드셰이크만 처리하고 실제 발화
    분할은 Segmenter 가 맡는다.
    """
    await ws.accept()

    try:
        raw = await ws.receive_text()
        hs = Handshake.model_validate_json(raw)
    except Exception as e:
        logger.warning("핸드셰이크 실패: %s", e)
        await ws.close(code=1003, reason="handshake required")
        return

    if hs.sample_rate != settings.sample_rate:
        await ws.close(code=1003, reason=f"sampleRate must be {settings.sample_rate}")
        return

    vad = ws.app.state.vad_model.new_stream(settings.sample_rate)
    seg = Segmenter(
        vad,
        settings,
        base_offset_ms=hs.start_offset_ms,
        broadcast_id=hs.broadcast_id,
    )
    runner = ws.app.state.stt_runner

    dump_dir = settings.dump_dir / str(hs.broadcast_id)
    if settings.dump_utterances:
        dump_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "스트림 시작 broadcast=%s offset=%dms", hs.broadcast_id, hs.start_offset_ms
    )
    await ws.send_text(json.dumps({"type": "ready"}))

    # 아직 전사를 기다리는 발화 수. 종료할 때 이게 0이 될 때까지 기다려야
    # 마지막 발언의 전사를 흘리지 않는다.
    pending = _Pending()

    received = 0
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            data = msg.get("bytes")
            if data is not None:
                received += len(data)
                for u in seg.feed(data):
                    await _handle(ws, u, dump_dir, runner, pending)
                continue

            # 텍스트는 제어 메시지. eos = 오디오 끝(방송 종료).
            if _is_eos(msg.get("text")):
                logger.info("종료 신호 수신 broadcast=%s", hs.broadcast_id)
                break
    except WebSocketDisconnect:
        pass
    finally:
        # 스트림이 끝날 때 진행 중이던 발화를 회수한다.
        # 이것도 반드시 STT 로 보내야 한다. 빠뜨리면 방송의 마지막 발언이
        # 통째로 누락된다.
        tail = seg.flush()
        if tail is not None:
            await _handle(ws, tail, dump_dir, runner, pending)
        await pending.drain(settings.stt_timeout_s + 5)
        logger.info(
            "스트림 종료 broadcast=%s 수신=%.1fKB 발화=%d건 음성비율=%.1f%%",
            hs.broadcast_id,
            received / 1024,
            seg.utterance_count,
            seg.speech_ratio * 100,
        )


class _Pending:
    """전사를 기다리는 발화 수를 센다."""

    def __init__(self) -> None:
        self.n = 0

    async def drain(self, timeout_s: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while self.n > 0 and loop.time() < deadline:
            await asyncio.sleep(0.1)
        if self.n > 0:
            logger.warning("전사 %d건을 못 기다리고 종료한다", self.n)


def _is_eos(text: str | None) -> bool:
    if not text:
        return False
    try:
        return json.loads(text).get("type") == "eos"
    except (json.JSONDecodeError, AttributeError):
        return False


async def _handle(
    ws: WebSocket, u: Utterance, dump_dir: Path, runner, pending: _Pending
) -> None:
    """발화 하나를 처리한다.

    STT 제출을 먼저 한다. 클라이언트 전송이 실패해도(연결이 이미 끊긴 경우)
    전사는 반드시 진행되어야 하기 때문이다.
    """
    pending.n += 1

    async def on_transcript(tr) -> None:
        pending.n -= 1
        await _emit_transcript(ws, tr)

    if not runner.submit(u, on_transcript):
        pending.n -= 1

    try:
        await _emit(ws, u, dump_dir)
    except Exception:
        logger.debug("발화 #%d 알림 전송 실패 (연결 종료됨)", u.seq)


async def _emit(ws: WebSocket, u: Utterance, dump_dir: Path) -> None:
    path = None
    if settings.dump_utterances:
        path = dump_dir / f"{u.seq:04d}_{u.start_ms}-{u.end_ms}_{u.reason}.wav"
        # 파일 쓰기는 블로킹이라 이벤트 루프 밖으로 뺀다. 그대로 두면 쓰는 동안
        # 다른 오디오 수신이 멈춘다.
        await asyncio.to_thread(
            path.write_bytes, pcm16_to_wav(u.pcm, settings.sample_rate)
        )

    logger.info(
        "발화 #%d  %s ~ %s (%.1fs, %s)",
        u.seq,
        _fmt(u.start_ms),
        _fmt(u.end_ms),
        u.duration_ms / 1000,
        u.reason,
    )
    await ws.send_text(
        json.dumps(
            {
                "type": "utterance",
                "utteranceId": u.utterance_id,
                "seq": u.seq,
                "startMs": u.start_ms,
                "endMs": u.end_ms,
                "durationMs": u.duration_ms,
                "reason": str(u.reason),
                "dump": str(path) if path else None,
            }
        )
    )


async def _emit_transcript(ws: WebSocket, tr: Transcript) -> None:
    """전사 결과를 클라이언트로. 전사는 발화보다 몇 초 늦게 도착한다."""
    if tr.error:
        logger.warning("전사 실패 #%d: %s", tr.seq, tr.error)
    else:
        logger.info(
            '전사 #%d (%dms) "%s"',
            tr.seq,
            tr.latency_ms,
            tr.text if tr.text else "(빈 결과)",
        )
    try:
        await ws.send_text(
            json.dumps(
                {
                    "type": "transcript",
                    "utteranceId": tr.utterance_id,
                    "seq": tr.seq,
                    "startMs": tr.start_ms,
                    "endMs": tr.end_ms,
                    "text": tr.text,
                    "latencyMs": tr.latency_ms,
                    "error": tr.error,
                },
                ensure_ascii=False,
            )
        )
    except Exception:
        # 전사가 돌아오기 전에 연결이 끊겼을 수 있다. 정상 상황이다.
        logger.debug("전사 #%d 전송 실패 (연결 종료됨)", tr.seq)


def _fmt(ms: int) -> str:
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}.{ms:03d}"
