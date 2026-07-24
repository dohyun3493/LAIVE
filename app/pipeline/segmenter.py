import logging
from collections import deque

import numpy as np

from app.config import Settings
from app.pipeline.vad import VadLike
from app.schemas import EndReason, Utterance

logger = logging.getLogger(__name__)


class Segmenter:
    """VAD 확률 흐름을 보고 발화의 시작과 끝을 결정하는 상태 기계.

    FastAPI 에 의존하지 않는 순수 모듈이다. WebSocket 없이 WAV 파일만으로
    검증할 수 있어야 파라미터 튜닝이 가능하기 때문이다.
    """

    def __init__(
        self,
        vad: VadLike,
        cfg: Settings,
        base_offset_ms: int = 0,
        broadcast_id: int = 0,
    ) -> None:
        self._vad = vad
        self._cfg = cfg
        self._base_offset_ms = base_offset_ms
        self._broadcast_id = broadcast_id

        self._frame_bytes = cfg.frame_samples * 2
        self._pad_samples = cfg.ms_to_samples(cfg.speech_pad_ms)
        self._min_silence_samples = cfg.ms_to_samples(cfg.min_silence_ms)
        self._min_speech_samples = cfg.ms_to_samples(cfg.min_speech_ms)
        self._max_utterance_samples = cfg.ms_to_samples(cfg.max_utterance_ms)

        self._leftover = bytearray()
        self._consumed = 0  # 지금까지 처리한 총 샘플 수
        self._seq = 0

        self._triggered = False
        self._speech = bytearray()
        self._speech_start = 0
        # 패딩을 뺀 '실제 음성' 구간. 최소 발화 길이는 이 값으로 재야 한다.
        # 패딩 포함 구간으로 재면 96ms 노이즈도 앞뒤 424ms 가 붙어 기준을
        # 통과해버려 필터가 무력화된다.
        self._voice_start = 0
        self._voice_end = 0
        self._silence_run = 0
        # 발화 시작 직전 오디오를 들고 있다가 앞에 덧붙인다
        pad_frames = max(1, -(-self._pad_samples // cfg.frame_samples))
        self._prepad: deque[bytes] = deque(maxlen=pad_frames)

        # 통계 (침묵 비율 확인용)
        self.frames_total = 0
        self.frames_speech = 0

    # ── 공개 API ──────────────────────────────────────────────

    @property
    def utterance_count(self) -> int:
        """지금까지 확정한 발화 수."""
        return self._seq

    @property
    def speech_ratio(self) -> float:
        """전체 프레임 중 음성으로 판정된 비율. 0에 가까우면 마이크 문제를 의심."""
        return self.frames_speech / self.frames_total if self.frames_total else 0.0

    def feed(self, pcm: bytes) -> list[Utterance]:
        """PCM16 바이트를 넣고, 이번에 확정된 발화들을 돌려받는다."""
        self._leftover += pcm
        out: list[Utterance] = []
        while len(self._leftover) >= self._frame_bytes:
            frame = bytes(self._leftover[: self._frame_bytes])
            del self._leftover[: self._frame_bytes]
            u = self._process_frame(frame)
            if u is not None:
                out.append(u)
        return out

    def flush(self) -> Utterance | None:
        """스트림이 끝났을 때 진행 중이던 발화를 마무리한다."""
        if not self._triggered:
            return None
        trim = max(0, self._silence_run - self._pad_samples)
        return self._close(trim, EndReason.STREAM_END)

    # ── 내부 ─────────────────────────────────────────────────

    def _process_frame(self, frame: bytes) -> Utterance | None:
        frame_start = self._consumed
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        prob = self._vad.probability(samples)
        self._consumed += self._cfg.frame_samples
        self.frames_total += 1

        if not self._triggered:
            if prob >= self._cfg.vad_start_threshold:
                pad = b"".join(self._prepad)
                self._prepad.clear()
                self._speech = bytearray(pad)
                self._speech += frame
                self._speech_start = frame_start - len(pad) // 2
                self._voice_start = frame_start
                self._voice_end = self._consumed
                self._silence_run = 0
                self._triggered = True
                self.frames_speech += 1
            else:
                self._prepad.append(frame)
            return None

        # 발화 진행 중
        self._speech += frame
        if prob < self._cfg.vad_end_threshold:
            self._silence_run += self._cfg.frame_samples
        else:
            self._silence_run = 0
            self._voice_end = self._consumed
            self.frames_speech += 1

        # 충분히 조용해졌으면 발화를 닫는다.
        # 뒤쪽은 패딩 길이만 남기고 잘라낸다(무음을 STT 로 보낼 이유가 없다).
        if self._silence_run >= self._min_silence_samples:
            trim = self._silence_run - self._pad_samples
            return self._close(trim, EndReason.SILENCE)

        # 무음이 안 와도 상한에 닿으면 강제로 끊는다.
        # 아직 말하는 중이므로 triggered 는 유지하고 다음 발화를 이어서 시작한다.
        if self._consumed - self._speech_start >= self._max_utterance_samples:
            return self._close(0, EndReason.MAX_LENGTH, keep_open=True)

        return None

    def _close(
        self, trim_samples: int, reason: EndReason, keep_open: bool = False
    ) -> Utterance | None:
        trim_samples = max(0, min(trim_samples, len(self._speech) // 2))
        end_sample = self._consumed - trim_samples
        pcm = bytes(self._speech[: len(self._speech) - trim_samples * 2])
        start_sample = self._speech_start

        # 단위는 '샘플'이다. min_speech 도 샘플로 환산돼 있으므로 그대로 비교한다.
        voice_samples = self._voice_end - self._voice_start

        if keep_open:
            # 이어지는 발화를 지금 지점부터 다시 모은다
            self._speech = bytearray()
            self._speech_start = end_sample
            self._voice_start = end_sample
            self._voice_end = end_sample
            # 끊긴 시점에 이미 쌓여 있던 무음이 다음 발화로 넘어가면
            # 종료 시점이 어긋난다
            self._silence_run = 0
        else:
            self._triggered = False
            self._speech = bytearray()
            self._silence_run = 0
            self._prepad.clear()

        if voice_samples < self._min_speech_samples:
            return None  # 기침·클릭 같은 짧은 노이즈

        self._seq += 1
        return Utterance(
            seq=self._seq,
            start_ms=self._base_offset_ms + self._cfg.samples_to_ms(start_sample),
            end_ms=self._base_offset_ms + self._cfg.samples_to_ms(end_sample),
            pcm=pcm,
            reason=reason,
            broadcast_id=self._broadcast_id,
        )
