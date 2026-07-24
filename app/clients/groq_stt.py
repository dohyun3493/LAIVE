import asyncio
import logging
import random

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

# Whisper 가 무음·잡음에 대해 뱉는 상투구. 유튜브 자막으로 학습한 탓에,
# 알아들을 내용이 없으면 소리를 옮기는 대신 '자막에서 가장 흔한 문장'을
# 지어낸다. 하지도 않은 말이 DB 에 쌓이면 리포트가 없는 사실을 만들어낸다.
#
# 통째로 일치할 때만 버린다 — 스트리머가 실제로 "감사합니다"라고 말했을 수도
# 있으므로 부분 일치로 지우면 진짜 발언을 삭제하게 된다.
HALLUCINATIONS = frozenset(
    {
        "감사합니다",
        "고맙습니다",
        "시청해주셔서 감사합니다",
        "시청해 주셔서 감사합니다",
        "끝까지 시청해주셔서 감사합니다",
        "구독과 좋아요 부탁드립니다",
        "구독 좋아요 알림설정",
        "다음 영상에서 만나요",
        "다음 시간에 만나요",
        "안녕히 계세요",
        "한글자막 by 한효정",
        "mbc 뉴스 이덕영입니다",
        "thank you",
        "thanks for watching",
        "please subscribe",
        "you",
        "bye",
    }
)

# 앞뒤 문장부호를 떼고 비교한다. "감사합니다" 는 걸러지는데 "감사합니다." 는
# 마침표 하나 때문에 통과하는 일을 막는다.
_TRIM = " \t\n.,!?~…·'\"“”‘’「」《》()[]"


class SttError(Exception):
    """재시도를 다 쓰고도 실패한 경우."""


class SttAuthError(SttError):
    """키가 잘못된 경우. 재시도해도 소용없다."""


class GroqStt:
    """Groq Whisper 전사 클라이언트.

    httpx 클라이언트는 밖에서 주입받는다. 커넥션 풀을 프로세스 전체가
    공유해야 매 요청마다 TLS 핸드셰이크를 다시 하지 않는다.
    """

    def __init__(self, client: httpx.AsyncClient, cfg: Settings) -> None:
        self._client = client
        self._cfg = cfg
        self._url = f"{cfg.groq_base_url.rstrip('/')}/audio/transcriptions"

    async def transcribe(self, wav: bytes, tag: str = "utterance") -> str:
        if not self._cfg.groq_api_key:
            raise SttAuthError("GROQ_API_KEY 가 비어 있다 (.env 확인)")

        data = {
            "model": self._cfg.stt_model,
            "language": self._cfg.stt_language,
            "response_format": "json",
            # 0 으로 고정해야 같은 오디오에 같은 결과가 나온다. 재현 가능해야
            # 전사가 이상할 때 원인을 추적할 수 있다.
            "temperature": "0",
        }
        if self._cfg.stt_prompt:
            data["prompt"] = self._cfg.stt_prompt

        last: Exception | None = None
        for attempt in range(self._cfg.stt_max_retries + 1):
            try:
                r = await self._client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._cfg.groq_api_key}"},
                    data=data,
                    files={"file": (f"{tag}.wav", wav, "audio/wav")},
                    timeout=self._cfg.stt_timeout_s,
                )
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = e
                await self._backoff(attempt, None)
                continue

            if r.status_code == 200:
                return self._clean(r.json().get("text", ""))

            if r.status_code in (401, 403):
                # 키 문제는 재시도해도 똑같다. 바로 올린다.
                raise SttAuthError(f"인증 실패 {r.status_code}: {r.text[:200]}")

            if r.status_code == 429 or r.status_code >= 500:
                last = SttError(f"HTTP {r.status_code}: {r.text[:200]}")
                await self._backoff(attempt, r.headers.get("retry-after"))
                continue

            # 4xx 는 요청 자체가 잘못된 것이라 재시도 의미가 없다
            raise SttError(f"HTTP {r.status_code}: {r.text[:200]}")

        raise SttError(f"{self._cfg.stt_max_retries + 1}회 시도 실패: {last}")

    async def _backoff(self, attempt: int, retry_after: str | None) -> None:
        if retry_after:
            try:
                await asyncio.sleep(min(float(retry_after), 30.0))
                return
            except ValueError:
                pass
        # 지수 백오프 + 지터. 지터가 없으면 여러 워커가 동시에 재시도해서
        # 레이트리밋을 다시 때린다.
        delay = min(2**attempt, 8) * (0.5 + random.random())
        await asyncio.sleep(delay)

    def _clean(self, text: str) -> str:
        text = text.strip()
        if not self._cfg.stt_drop_hallucinations:
            return text

        # 문장부호와 공백을 제거한 형태로 비교한다.
        norm = text.strip(_TRIM).lower()
        norm = " ".join(norm.split())  # 연속 공백 정리
        if norm in HALLUCINATIONS:
            # 조용히 버리지 않는다. 잦으면 VAD 임계값이 낮다는 신호다.
            logger.info("환각으로 판단해 버림: %r", text)
            return ""
        return text
