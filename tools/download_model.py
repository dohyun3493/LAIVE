"""Silero VAD 모델을 내려받는다.

모델 파일(2.3MB 바이너리)은 git 에 넣지 않으므로 클론 후 한 번 실행해야 한다.

    uv run python tools/download_model.py
"""

import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
DEST = Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"


def main() -> None:
    if DEST.exists():
        print(f"이미 있음: {DEST} ({DEST.stat().st_size:,} bytes)")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"다운로드: {URL}")
    urllib.request.urlretrieve(URL, DEST)
    size = DEST.stat().st_size
    if size < 1_000_000:
        DEST.unlink()
        sys.exit(f"파일이 너무 작다({size} bytes). 다운로드 실패로 보고 삭제했다.")
    print(f"완료: {DEST} ({size:,} bytes)")


if __name__ == "__main__":
    main()
