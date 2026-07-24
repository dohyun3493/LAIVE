import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import Transcript

logger = logging.getLogger(__name__)


class JsonlSink:
    """방송별 JSONL 파일에 한 줄씩 이어 쓴다.

    한 줄 = 전사 하나라서 중간에 프로세스가 죽어도 앞부분은 온전하다.
    JSON 배열로 쓰면 닫는 괄호가 없어 파일 전체가 깨진다.

    파라미터를 바꿔가며 테스트할 때 결과를 비교하려면 어딘가 남아야 한다.
    터미널 출력은 창을 닫으면 사라진다.
    """

    def __init__(self, base_dir: Path) -> None:
        self._dir = base_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        logger.info("전사 저장 위치: %s", self._dir)

    def _path(self, broadcast_id: int) -> Path:
        return self._dir / f"{broadcast_id}.jsonl"

    async def save(self, tr: Transcript) -> None:
        row = {
            "utteranceId": tr.utterance_id,
            "seq": tr.seq,
            "startMs": tr.start_ms,
            "endMs": tr.end_ms,
            "durationMs": tr.end_ms - tr.start_ms,
            "text": tr.text,
            "latencyMs": tr.latency_ms,
            "model": tr.model,
            "error": tr.error,
            "savedAt": datetime.now(timezone.utc).isoformat(),
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        path = self._path(tr.broadcast_id)

        # 워커가 여러 개라 같은 파일에 동시에 쓸 수 있다.
        async with self._lock:
            # 파일 쓰기는 블로킹이라 이벤트 루프 밖으로 뺀다.
            await asyncio.to_thread(_append, path, line)

    async def close(self) -> None:
        return None


def _append(path: Path, line: str) -> None:
    # 기동 후 폴더가 사라질 수 있다(정리하다 지우는 경우). 매번 확인하면
    # 서버를 재시작하지 않아도 계속 동작한다.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
