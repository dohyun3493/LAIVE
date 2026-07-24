import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class VadLike(Protocol):
    """Segmenter 가 VAD 에게 기대하는 최소 규약.

    구체 클래스 대신 이 규약에 의존하면, 테스트에서 확률을 직접 주입하는
    가짜 VAD 를 넣어도 타입이 어긋나지 않는다.
    """

    def probability(self, frame: np.ndarray) -> float: ...


class VadModel:
    """ONNX 세션 홀더.

    세션은 로딩이 무겁지만 그 자체는 무상태라 프로세스당 하나만 만들어
    공유한다. 발화 맥락을 담는 RNN state 는 VadStream 이 따로 들고 있다.
    """

    def __init__(self, model_path: Path) -> None:
        opts = ort.SessionOptions()
        # 오디오 1채널 실시간 처리라 병렬화 이득이 없다. 스레드를 늘리면
        # 오히려 컨텍스트 스위칭 비용만 붙는다.
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        logger.info("Silero VAD 로딩 완료: %s", model_path)

    def new_stream(self, sample_rate: int) -> "VadStream":
        return VadStream(self._session, sample_rate)


class VadStream:
    """연결 하나에 대한 VAD 상태."""

    __slots__ = ("_session", "_sr", "_state", "_context", "_context_size")

    def __init__(self, session: ort.InferenceSession, sample_rate: int) -> None:
        self._session = session
        self._sr = np.array(sample_rate, dtype=np.int64)
        # Silero v5 는 프레임 앞에 직전 프레임의 꼬리를 붙여서 넣어야 한다.
        # 16kHz 는 64 샘플, 8kHz 는 32 샘플.
        self._context_size = 64 if sample_rate == 16000 else 32
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        """512 샘플 프레임이 사람 목소리일 확률(0~1).

        모델에는 512 가 아니라 '직전 프레임의 마지막 64 샘플 + 이번 512 샘플'
        총 576 샘플을 넣는다. 모델이 입력 크기를 [None, None] 으로 선언해
        512 만 넣어도 에러 없이 통과하지만, 반환값은 의미 없는 값이 된다
        (실제 음성에도 확률이 0.002 로 나온다).

        프레임을 순서대로 넣어야 한다. 내부 상태와 context 가 모두 이전
        프레임에 의존하므로 건너뛰거나 순서가 바뀌면 판정이 망가진다.
        """
        x = frame.reshape(1, -1)
        out, self._state = self._session.run(
            None,
            {
                "input": np.concatenate([self._context, x], axis=1),
                "state": self._state,
                "sr": self._sr,
            },
        )
        self._context = x[:, -self._context_size :]
        return float(out[0][0])
