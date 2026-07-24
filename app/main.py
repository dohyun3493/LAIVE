import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api import ws_audio
from app.clients.groq_stt import GroqStt
from app.config import settings
from app.pipeline.runner import SttRunner
from app.pipeline.vad import VadModel
from app.sink.base import NullSink
from app.sink.jsonl import JsonlSink

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 프로세스 수명 자원은 전부 여기서 만든다.
    # ONNX 세션은 로딩이 무겁고 무상태라 한 번만 만들어 공유한다.
    app.state.vad_model = VadModel(settings.vad_model_path)

    # httpx 클라이언트를 공유해야 요청마다 TLS 핸드셰이크를 다시 하지 않는다.
    app.state.http = httpx.AsyncClient()
    app.state.sink = _make_sink()
    app.state.stt_runner = SttRunner(
        GroqStt(app.state.http, settings), settings, app.state.sink
    )
    await app.state.stt_runner.start()

    logger.info(
        "VAD start=%.2f end=%.2f pad=%dms min_silence=%dms min_speech=%dms max_utt=%dms",
        settings.vad_start_threshold,
        settings.vad_end_threshold,
        settings.speech_pad_ms,
        settings.min_silence_ms,
        settings.min_speech_ms,
        settings.max_utterance_ms,
    )
    if not settings.groq_api_key:
        logger.warning(
            "GROQ_API_KEY 가 비어 있다. 발화 분할은 동작하지만 전사는 전부 실패한다."
        )

    yield

    await app.state.stt_runner.stop()
    await app.state.sink.close()
    await app.state.http.aclose()


def _make_sink():
    if settings.transcript_sink == "jsonl":
        return JsonlSink(settings.transcript_dir)
    if settings.transcript_sink == "none":
        logger.warning("전사를 저장하지 않는다 (TRANSCRIPT_SINK=none)")
        return NullSink()
    raise ValueError(f"알 수 없는 TRANSCRIPT_SINK: {settings.transcript_sink!r}")


app = FastAPI(title="LAIVE AI", version="0.2.0", lifespan=lifespan)
app.include_router(ws_audio.router)


@app.get("/health")
async def health() -> dict:
    runner: SttRunner = app.state.stt_runner
    return {
        "status": "ok",
        "vadLoaded": hasattr(app.state, "vad_model"),
        "sttConfigured": bool(settings.groq_api_key),
        "sttModel": settings.stt_model,
        "sttPending": runner.pending,
        "sttDropped": runner.dropped,
        "sampleRate": settings.sample_rate,
        "frameMs": settings.frame_ms,
    }
