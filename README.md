# LAIVE AI

방송 중 위험 발언을 실시간 감지하는 AI 서비스.
마이크 오디오 → VAD(발화 구간 추출) → STT(전사) → (예정) 위험 판정.

> ⚠️ 임시 저장소입니다. `.env`(API 키)는 절대 커밋하지 마세요.

## 빠른 시작

```bash
uv sync
uv run python tools/download_model.py   # Silero VAD 모델 (2.3MB)
cp .env.example .env                     # 이후 .env 에 GROQ_API_KEY 입력
docker compose up -d                     # Postgres + Redis
uv run uvicorn app.main:app --reload
```

상태 확인:

```bash
curl http://127.0.0.1:8000/health
```

`"sttConfigured": true` 면 정상. 마이크 테스트:

```bash
uv run python tools/feed_from_mic.py
```

자세한 환경설정은 [SETUP.md](SETUP.md) 참고.

## 요구 사항

- Python 3.12 (3.13+ 불가)
- uv, Docker
- Groq API 키 (https://console.groq.com, 무료)

## 구조

```
app/
├─ main.py         앱 조립 + 수명 관리
├─ config.py       설정 (.env 로 덮어쓰기)
├─ schemas.py      데이터 모델
├─ api/            WebSocket 엔드포인트
├─ pipeline/       VAD · 발화 분할 · STT 큐  (핵심 로직)
├─ clients/        Groq STT 호출
├─ sink/           전사 저장
└─ util/
tools/             개발용 클라이언트 (마이크/파일 입력, 진단)
tests/
```

## 진행 상태

- [x] VAD 발화 분할
- [x] Groq Whisper 전사
- [ ] 사전매칭 (Aho-Corasick)
- [ ] LLM 위험 판정
- [ ] Spring 연동 · 리포트 생성
