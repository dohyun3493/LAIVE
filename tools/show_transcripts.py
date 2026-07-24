"""저장된 전사를 보고 통계를 낸다.

파라미터를 바꿔가며 테스트할 때 이전 결과와 비교하기 위한 도구다.

    uv run python tools/show_transcripts.py            방송 1
    uv run python tools/show_transcripts.py --id 2
    uv run python tools/show_transcripts.py --stats    본문 없이 통계만
"""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data" / "transcripts"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--id", type=int, default=1)
    p.add_argument("--stats", action="store_true")
    args = p.parse_args()

    path = BASE / f"{args.id}.jsonl"
    if not path.exists():
        sys.exit(f"없음: {path}\n먼저 마이크나 파일을 흘려보내세요.")

    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    ok = [r for r in rows if not r["error"] and r["text"]]
    empty = [r for r in rows if not r["error"] and not r["text"]]
    failed = [r for r in rows if r["error"]]

    if not args.stats:
        for r in rows:
            head = f"  #{r['seq']:>3}  {r['startMs'] / 1000:7.2f}s ({r['durationMs'] / 1000:5.2f}s)"
            if r["error"]:
                print(f"{head}  [실패] {r['error'][:60]}")
            elif not r["text"]:
                print(f"{head}  (빈 결과)")
            else:
                print(f"{head}  {r['text']}")
        print()

    print(f"파일     : {path}")
    print(f"전체     : {len(rows)}건  (성공 {len(ok)} / 빈결과 {len(empty)} / 실패 {len(failed)})")
    if ok:
        dur = [r["durationMs"] for r in ok]
        lat = [r["latencyMs"] for r in ok]
        chars = [len(r["text"]) for r in ok]
        print(f"발화 길이: 평균 {sum(dur) / len(dur) / 1000:.1f}s  최대 {max(dur) / 1000:.1f}s")
        print(f"전사 지연: 평균 {sum(lat) / len(lat):.0f}ms  최대 {max(lat)}ms")
        print(f"글자 수  : 평균 {sum(chars) / len(chars):.0f}자  총 {sum(chars)}자")
        # 발화가 길수록 Whisper 가 문맥을 잃는다. 15초에 가까우면 min_silence 를 줄여볼 것.
        long_ones = [d for d in dur if d > 10000]
        if long_ones:
            print(f"  주의: 10초 넘는 발화 {len(long_ones)}건 - MIN_SILENCE_MS 를 줄여볼 것")


if __name__ == "__main__":
    main()
