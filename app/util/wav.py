import io
import wave


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """PCM16 모노 → WAV 바이트."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def read_wav_pcm16(path: str) -> tuple[bytes, int]:
    """WAV 파일 → (PCM 바이트, 샘플레이트). 모노 16비트만 허용."""
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(
                f"모노 16비트 WAV 만 지원합니다 "
                f"(현재 {w.getnchannels()}채널 {w.getsampwidth() * 8}비트). "
                f'변환: ffmpeg -i "{path}" -ac 1 -ar 16000 -sample_fmt s16 out.wav'
            )
        return w.readframes(w.getnframes()), w.getframerate()
