import uuid
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field


class EndReason(StrEnum):
    SILENCE = "silence"
    MAX_LENGTH = "max_length"
    STREAM_END = "stream_end"


@dataclass(slots=True)
class Utterance:
    seq: int
    start_ms: int
    end_ms: int
    pcm: bytes = field(repr=False)
    reason: EndReason
    broadcast_id: int = 0
    utterance_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(slots=True)
class Transcript:
    utterance_id: str
    seq: int
    start_ms: int
    end_ms: int
    text: str
    latency_ms: int
    model: str
    broadcast_id: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class Handshake(BaseModel):
    broadcast_id: int = Field(alias="broadcastId")
    # 웹소켓이 연결된 시점까지 경과한 시간
    start_offset_ms: int = Field(default=0, alias="startOffsetMs")
    sample_rate: int = Field(default=16000, alias="sampleRate")

    model_config = {"populate_by_name": True}
