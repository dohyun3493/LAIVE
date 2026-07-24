import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from app.clients.groq_stt import GroqStt, SttAuthError, SttError
from app.config import Settings
from app.schemas import Transcript, Utterance
from app.sink.base import TranscriptSink
from app.util.wav import pcm16_to_wav

logger = logging.getLogger(__name__)

OnTranscript = Callable[[Transcript], Awaitable[None]]


class SttRunner:
    """발화를 큐에 받아 워커 여러 개로 전사한다.

    VAD 루프와 STT 를 큐로 갈라놓는 것이 핵심이다. STT 는 네트워크 왕복이라
    수백 ms~수 초가 걸리는데, VAD 루프에서 직접 await 하면 그동안 들어오는
    오디오가 밀려 발화를 놓친다.
    """

    def __init__(self, stt: GroqStt, cfg: Settings, sink: TranscriptSink) -> None:
        self._stt = stt
        self._cfg = cfg
        self._sink = sink
        self._queue: asyncio.Queue[tuple[Utterance, OnTranscript]] = asyncio.Queue(
            maxsize=cfg.stt_queue_max
        )
        self._workers: list[asyncio.Task] = []
        self.dropped = 0

    async def start(self) -> None:
        self._workers = [
            asyncio.create_task(self._worker(i), name=f"stt-worker-{i}")
            for i in range(self._cfg.stt_workers)
        ]
        logger.info("STT 워커 %d개 시작 (model=%s)", len(self._workers), self._cfg.stt_model)

    async def stop(self) -> None:
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    def submit(self, u: Utterance, on_done: OnTranscript) -> bool:
        """발화를 큐에 넣는다. 큐가 가득 차면 False.

        가득 찬다는 건 STT 가 입력 속도를 못 따라간다는 뜻이므로 정상 상황이
        아니다. 조용히 넘기지 않고 반드시 로그로 남긴다.
        """
        try:
            self._queue.put_nowait((u, on_done))
            return True
        except asyncio.QueueFull:
            self.dropped += 1
            logger.error(
                "STT 큐 가득참(%d). 발화 #%d 처리 불가. 누적 %d건 "
                "- stt_workers 를 늘리거나 레이트리밋을 확인할 것",
                self._cfg.stt_queue_max,
                u.seq,
                self.dropped,
            )
            return False

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    async def _worker(self, idx: int) -> None:
        while True:
            u, on_done = await self._queue.get()
            try:
                tr = await self._transcribe(u)
                # 저장을 먼저 한다. 클라이언트 전송이 실패해도(연결이 끊긴
                # 경우) 전사 자체는 남아야 한다.
                await self._sink.save(tr)
                await on_done(tr)
            except asyncio.CancelledError:
                raise
            except Exception:
                # 워커는 절대 죽으면 안 된다. 죽으면 이후 발화가 전부 큐에 쌓인다.
                logger.exception("STT 워커 %d 처리 중 예외 (발화 #%d)", idx, u.seq)
            finally:
                self._queue.task_done()

    async def _transcribe(self, u: Utterance) -> Transcript:
        t0 = time.perf_counter()
        wav = pcm16_to_wav(u.pcm, self._cfg.sample_rate)
        text, error = "", None
        try:
            text = await self._stt.transcribe(wav, tag=f"{u.seq:04d}")
        except SttAuthError as e:
            error = f"auth: {e}"
            logger.error("STT 인증 실패 - .env 의 GROQ_API_KEY 를 확인하세요: %s", e)
        except SttError as e:
            error = str(e)
            logger.warning("STT 실패 발화 #%d: %s", u.seq, e)

        return Transcript(
            utterance_id=u.utterance_id,
            seq=u.seq,
            start_ms=u.start_ms,
            end_ms=u.end_ms,
            text=text,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            model=self._cfg.stt_model,
            broadcast_id=u.broadcast_id,
            error=error,
        )
