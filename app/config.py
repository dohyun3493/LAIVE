from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  
    )

    # ── 오디오 포맷 (Silero v5 가 요구하는 값이라 변경 불가) ──
    sample_rate: int = 16000
    frame_samples: int = 512  # 32ms

    # ── VAD 모델 ──
    vad_model_path: Path = BASE_DIR / "models" / "silero_vad.onnx"

    # ── 발화 분할 파라미터 ──
    vad_start_threshold: float = 0.5
    vad_end_threshold: float = 0.35
    # 임계값을 넘은 시점엔 이미 첫 음절이 시작된 뒤다.
    speech_pad_ms: int = 200
    # 숨 쉬는 짧은 쉼으로 발화가 끊기지 않도록
    min_silence_ms: int = 500
    # 기침·클릭 같은 짧은 노이즈 제거
    min_speech_ms: int = 250
    # VAD 는 무음이 와야 발화를 닫는다. 쉬지 않고 말하면 그동안 STT 가 한 번도
    # 돌지 않으므로 상한을 두고 강제로 끊는다.
    max_utterance_ms: int = 15000

    # ── STT (Groq Whisper) ──
    # 키는 .env 에만 둔다. 코드나 커밋에 절대 넣지 않는다.
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    stt_model: str = "whisper-large-v3"
    stt_language: str = "ko"
    # Whisper 에 주는 힌트. 도메인 용어나 스트리머 말투를 넣으면 정확도가
    # 올라간다. 비워도 동작한다.
    stt_prompt: str = ""
    stt_timeout_s: float = 30.0
    stt_max_retries: int = 3
    # 긴 발화를 처리하는 동안 다음 발화가 밀리지 않도록 여러 개를 동시에 돌린다.
    stt_workers: int = 2
    # 큐가 이만큼 차면 STT 가 입력 속도를 못 따라간다는 뜻이다.
    # 조용히 버리지 않고 에러로 남긴다.
    stt_queue_max: int = 200
    # Whisper 는 무음이나 잡음에 대해 학습 데이터의 상투구를 뱉는 버릇이 있다
    # ("시청해주셔서 감사합니다" 등). 통째로 일치하면 버린다.
    stt_drop_hallucinations: bool = True

    # ── 전사 저장 ──
    # jsonl = 파일에 저장(개발), none = 저장 안 함.
    # Spring 엔드포인트가 준비되면 spring 을 추가한다.
    transcript_sink: str = "jsonl"
    transcript_dir: Path = BASE_DIR / "data" / "transcripts"

    # ── 개발용: 잘라낸 발화를 WAV 로 덤프해 직접 들어보기 위함 ──
    # 기본값 False. 켜두면 방송 내내 음성 원본이 디스크에 쌓여 용량도 문제지만
    # 개인정보 측면에서도 위험하다. 개발 중에만 .env 로 켠다.
    dump_utterances: bool = False
    dump_dir: Path = BASE_DIR / "dumps"

    log_level: str = "INFO"

    @property
    def frame_ms(self) -> int:
        return self.frame_samples * 1000 // self.sample_rate

    def ms_to_samples(self, ms: int) -> int:
        return ms * self.sample_rate // 1000

    def samples_to_ms(self, samples: int) -> int:
        return samples * 1000 // self.sample_rate


settings = Settings()
