"""Segmenter 상태 기계 검증.

실제 음성 대신 VAD 확률을 직접 주입한다. 오프셋 계산·앞쪽 패딩·뒤쪽 무음
절삭은 결정적인 로직이라 이 방식이 가장 확실하게 검증된다.

    uv run python tests/test_segmenter.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.pipeline.segmenter import Segmenter  # noqa: E402
from app.schemas import EndReason  # noqa: E402

FRAME_BYTES = settings.frame_samples * 2
SILENT = b"\x00" * FRAME_BYTES


class StubVad:
    """미리 정해둔 확률을 순서대로 돌려주는 가짜 VAD."""

    def __init__(self, probs: list[float]) -> None:
        self._probs = probs
        self._i = 0

    def probability(self, frame) -> float:
        p = self._probs[self._i] if self._i < len(self._probs) else 0.0
        self._i += 1
        return p


def run(probs: list[float], base_offset_ms: int = 0):
    seg = Segmenter(StubVad(probs), settings, base_offset_ms)
    out = []
    for _ in probs:
        out += seg.feed(SILENT)
    tail = seg.flush()
    if tail:
        out.append(tail)
    return out


def check(name: str, cond: bool, detail: str = "") -> None:
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        globals()["FAILED"] = True


FAILED = False
FRAME_MS = settings.frame_ms
print(f"프레임={FRAME_MS}ms  패딩={settings.speech_pad_ms}ms  "
      f"최소무음={settings.min_silence_ms}ms  최대발화={settings.max_utterance_ms}ms\n")

# ── 1. 기본 발화 하나 ─────────────────────────────────────
print("1) 무음 30 - 발화 30 - 무음 40")
us = run([0.0] * 30 + [0.9] * 30 + [0.0] * 40)
check("발화 1건", len(us) == 1, f"실제 {len(us)}건")
if us:
    u = us[0]
    speech_start_ms = 30 * FRAME_MS
    speech_end_ms = 60 * FRAME_MS
    print(f"      실제 음성 구간: {speech_start_ms}ms ~ {speech_end_ms}ms")
    print(f"      잘라낸 구간:    {u.start_ms}ms ~ {u.end_ms}ms  ({u.reason})")
    check("앞쪽에 패딩이 붙음", u.start_ms < speech_start_ms,
          f"{speech_start_ms - u.start_ms}ms 앞부터")
    check("앞쪽 패딩이 과하지 않음", speech_start_ms - u.start_ms <= settings.speech_pad_ms + FRAME_MS)
    check("뒤쪽에 패딩이 붙음", u.end_ms > speech_end_ms,
          f"{u.end_ms - speech_end_ms}ms 뒤까지")
    check("뒤쪽 무음이 절삭됨", u.end_ms - speech_end_ms <= settings.speech_pad_ms + FRAME_MS)
    check("종료 사유가 silence", u.reason == EndReason.SILENCE)
    check("PCM 길이가 구간과 일치",
          abs(len(u.pcm) // 2 * 1000 // settings.sample_rate - u.duration_ms) <= FRAME_MS)

# ── 2. 짧은 노이즈는 버린다 ────────────────────────────────
print("\n2) 무음 20 - 노이즈 3(96ms) - 무음 30")
us = run([0.0] * 20 + [0.9] * 3 + [0.0] * 30)
check("발화 0건 (최소 250ms 미달)", len(us) == 0, f"실제 {len(us)}건")

# ── 3. 짧은 쉼으로 쪼개지지 않는다 ─────────────────────────
print("\n3) 발화 20 - 쉼 8(256ms) - 발화 20 - 무음 40")
us = run([0.0] * 10 + [0.9] * 20 + [0.0] * 8 + [0.9] * 20 + [0.0] * 40)
check("발화 1건으로 이어짐", len(us) == 1, f"실제 {len(us)}건")

# ── 4. 확률 진동으로 쪼개지지 않는다 (히스테리시스) ────────
print("\n4) 시작/종료 임계값 사이(0.42)에서 진동")
us = run([0.0] * 10 + [0.9] * 5 + [0.42, 0.42] * 15 + [0.9] * 5 + [0.0] * 40)
check("발화 1건", len(us) == 1, f"실제 {len(us)}건")

# ── 5. 최대 길이 강제 컷 ──────────────────────────────────
n = int(20000 / FRAME_MS)  # 20초 연속 발화
print(f"\n5) 20초 연속 발화 ({n}프레임)")
us = run([0.0] * 10 + [0.9] * n + [0.0] * 40)
check("2건 이상으로 분할", len(us) >= 2, f"실제 {len(us)}건")
if us:
    check("첫 발화가 상한 이내",
          us[0].duration_ms <= settings.max_utterance_ms + FRAME_MS,
          f"{us[0].duration_ms}ms")
    check("첫 발화 사유가 max_length", us[0].reason == EndReason.MAX_LENGTH)
    check("발화 간 간격이 없음(연속)",
          all(us[i].start_ms == us[i - 1].end_ms for i in range(1, len(us))))

# ── 6. 스트림 종료 시 마무리 ──────────────────────────────
print("\n6) 말하는 도중 연결 종료")
us = run([0.0] * 10 + [0.9] * 30)
check("발화 1건 회수", len(us) == 1, f"실제 {len(us)}건")
if us:
    check("종료 사유가 stream_end", us[0].reason == EndReason.STREAM_END)

# ── 7. 오프셋 원점 반영 ───────────────────────────────────
print("\n7) 방송 1시간 12분 지점부터 연결 (base_offset)")
base = 4_320_000
us = run([0.0] * 30 + [0.9] * 30 + [0.0] * 40, base_offset_ms=base)
check("오프셋에 원점이 더해짐", bool(us) and us[0].start_ms > base,
      f"{us[0].start_ms}ms" if us else "")

print("\n" + ("실패한 항목이 있습니다." if FAILED else "전부 통과."))
sys.exit(1 if FAILED else 0)
