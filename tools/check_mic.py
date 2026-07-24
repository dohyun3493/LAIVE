"""마이크가 실제로 소리를 담고 있는지 진단한다.

'말해도 아무 반응이 없다'는 증상은 원인이 여러 개다. 이 스크립트는 그중
'입력 신호 자체가 없는 경우'를 먼저 걸러낸다.

    uv run python tools/check_mic.py            기본 장치 3초 측정
    uv run python tools/check_mic.py --scan     모든 입력 장치 훑기
    uv run python tools/check_mic.py --vad      VAD 확률까지 확인
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402

SR = 16000


def measure(device: int | None, seconds: float) -> np.ndarray:
    rec = sd.rec(
        int(SR * seconds), samplerate=SR, channels=1, dtype="int16", device=device
    )
    sd.wait()
    return rec.flatten()


def report(a: np.ndarray) -> tuple[int, float]:
    peak = int(np.abs(a).max())
    rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    return peak, rms


def verdict(peak: int) -> str:
    if peak == 0:
        return "무음 (완전히 0 - 장치/권한 문제)"
    if peak < 100:
        return "거의 무음 (음소거 의심)"
    if peak < 1000:
        return "매우 작음"
    if peak < 20000:
        return "정상"
    return "너무 큼 (클리핑 위험)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--vad", action="store_true")
    args = p.parse_args()

    if args.scan:
        print("입력 장치를 1초씩 훑습니다. 계속 말하고 계세요.\n")
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] < 1:
                continue
            try:
                peak, rms = report(measure(i, 1.0))
                print(f"  [{i:2}] peak={peak:6d} rms={rms:8.1f}  {verdict(peak)}")
            except Exception as e:
                print(f"  [{i:2}] 사용 불가: {str(e)[:50]}")
        return

    name = sd.query_devices(args.device if args.device is not None else sd.default.device[0])["name"]
    print(f"장치: {name}")
    print(f"{args.seconds:.0f}초간 측정합니다. 지금 말하세요...")
    a = measure(args.device, args.seconds)
    peak, rms = report(a)
    print(f"\n  최대 진폭 : {peak:6d} / 32767   ({peak / 32767 * 100:.1f}%)")
    print(f"  평균(RMS) : {rms:8.1f}")
    print(f"  판정      : {verdict(peak)}")

    if args.vad:
        from app.config import settings
        from app.pipeline.vad import VadModel

        stream = VadModel(settings.vad_model_path).new_stream(SR)
        probs = []
        for i in range(0, len(a) - 512, 512):
            f = a[i : i + 512].astype(np.float32) / 32768.0
            probs.append(stream.probability(f))
        probs = np.array(probs)
        print(f"\n  VAD 최대 확률 : {probs.max():.3f}")
        print(f"  VAD 평균 확률 : {probs.mean():.3f}")
        print(f"  0.5 넘은 프레임: {(probs >= 0.5).sum()} / {len(probs)}")
        if probs.max() < 0.5:
            print("  → 임계값 0.5 를 한 번도 못 넘었다. 발화가 안 잡히는 이유.")


if __name__ == "__main__":
    main()
