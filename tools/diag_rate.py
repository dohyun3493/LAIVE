"""샘플레이트가 원인인지 가린다.

한 번 녹음해서 여러 해석 방식으로 VAD 를 돌려본다. 어느 쪽에서 확률이
튀는지 보면 원인이 특정된다. 들어볼 수 있게 WAV 도 남긴다.

    uv run python tools/diag_rate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import soxr  # noqa: E402

from app.config import settings  # noqa: E402
from app.pipeline.vad import VadModel  # noqa: E402
from app.util.wav import pcm16_to_wav  # noqa: E402

SECONDS = 5
OUT = Path(__file__).resolve().parent.parent / "dumps" / "diag"


def vad_stats(pcm16: np.ndarray, model: VadModel) -> tuple[float, float, int, int]:
    st = model.new_stream(16000)
    probs = []
    for i in range(0, len(pcm16) - 512, 512):
        probs.append(st.probability(pcm16[i : i + 512].astype(np.float32) / 32768.0))
    p = np.array(probs) if probs else np.array([0.0])
    return p.max(), p.mean(), int((p >= 0.5).sum()), len(p)


def main() -> None:
    dev = sd.default.device[0]
    info = sd.query_devices(dev)
    native = int(info["default_samplerate"])
    print(f"장치: {info['name']}")
    print(f"장치 네이티브 레이트: {native}Hz")
    print(f"\n{SECONDS}초간 녹음합니다. 또박또박 말하세요...")

    rec = sd.rec(int(native * SECONDS), samplerate=native, channels=1, dtype="int16")
    sd.wait()
    raw = rec.flatten()
    print(f"녹음 완료: {len(raw)} 샘플 @ {native}Hz\n")

    OUT.mkdir(parents=True, exist_ok=True)
    model = VadModel(settings.vad_model_path)

    cases = []

    # A) 네이티브 그대로를 16kHz 인 척 해석 (= 레이트 불일치 상황 재현)
    cases.append(("A. 48k 데이터를 16k로 오해", raw))

    # B) 제대로 리샘플링
    res = soxr.resample(raw.astype(np.float32), native, 16000).astype(np.int16)
    cases.append(("B. 정상 리샘플링 (soxr)", res))

    # C) 단순 솎아내기 (필터 없이 3개당 1개)
    if native % 16000 == 0:
        cases.append((f"C. 단순 솎기 1/{native // 16000}", raw[:: native // 16000]))

    for name, data in cases:
        mx, mean, hits, total = vad_stats(data, model)
        tag = name.split(".")[0]
        path = OUT / f"{tag}.wav"
        path.write_bytes(pcm16_to_wav(data.tobytes(), 16000))
        flag = "  <== 인식됨" if mx >= 0.5 else ""
        print(f"{name}")
        print(f"    최대={mx:.3f}  평균={mean:.3f}  0.5초과={hits}/{total}{flag}")
        print(f"    -> {path}")

    print(f"\n{OUT} 안의 WAV 를 들어보세요.")
    print("B 만 정상으로 들리면 샘플레이트가 원인입니다.")


if __name__ == "__main__":
    main()
