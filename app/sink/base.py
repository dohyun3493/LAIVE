from typing import Protocol

from app.schemas import Transcript


class TranscriptSink(Protocol):
    """전사 결과를 어디에 남길지에 대한 규약.

    지금은 파일(JsonlSink)에 쌓지만, Spring 엔드포인트가 준비되면
    SpringSink 로 갈아끼운다. 파이프라인은 이 규약만 알기 때문에
    바꿔도 손댈 곳이 없다.
    """

    async def save(self, tr: Transcript) -> None: ...

    async def close(self) -> None: ...


class NullSink:
    """아무 데도 저장하지 않는다."""

    async def save(self, tr: Transcript) -> None:
        return None

    async def close(self) -> None:
        return None
