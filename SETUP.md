# LAIVE AI 서비스 — 환경 설정 가이드

파이썬 AI 서비스(VAD → STT → 위험 발언 감지) 개발 환경 세팅 문서.

---

## 1. 필수 프로그램 설치

Windows 관리자 PowerShell에서:

```powershell
winget install astral-sh.uv OpenJS.NodeJS.LTS Gyan.FFmpeg Docker.DockerDesktop
```

| 프로그램 | 용도 |
|---|---|
| uv | 파이썬 패키지/가상환경 관리 |
| Node.js | Electron 앱 (추후) |
| FFmpeg | 오디오 변환 |
| Docker Desktop | Postgres + Redis |

설치 후 **터미널을 새로 열어야** PATH가 잡힙니다.

> **Python은 3.12 고정.** 3.13 이상은 onnxruntime 설치가 깨집니다.
> 따로 설치할 필요 없이 `uv sync`가 3.12를 자동으로 받습니다.

> **Docker가 "virtualisation" 오류로 안 뜨면**, 관리자 PowerShell에서
> `wsl --install` 실행 후 **재부팅**하세요.

---

## 2. 프로젝트 세팅

클론 후 프로젝트 폴더에서 순서대로:

```bash
uv sync
```
```bash
uv run python tools/download_model.py
```
```bash
cp .env.example .env
```
```bash
docker compose up -d
```

그다음 `.env` 파일을 열어 Groq 키를 채웁니다:

```
GROQ_API_KEY=여기에_키
```

- 키 발급: https://console.groq.com (무료)
- **키는 절대 커밋 금지.** `.env`는 이미 .gitignore 처리됨.

---

## 3. 실행 & 확인

```bash
uv run uvicorn app.main:app --reload
```

다른 터미널에서:

```bash
curl http://127.0.0.1:8000/health
```

`"sttConfigured": true` 가 나오면 성공.
`false` 면 `.env`의 키가 비어 있는 것.

마이크 테스트:

```bash
uv run python tools/feed_from_mic.py
```

말하면 발화가 잘리고 전사 텍스트가 출력됩니다. `Ctrl+C`로 종료.

---

## 4. 버전 정보

### 런타임
| 항목 | 버전 |
|---|---|
| Python | 3.12 (3.13+ 불가) |
| uv | 0.11+ |
| Node.js | 24 LTS |
| FFmpeg | 8.1+ |
| Docker Engine | 29+ |
| Docker Compose | v5+ |

### 인프라 (docker-compose)
| 항목 | 버전 |
|---|---|
| PostgreSQL | 17-alpine |
| Redis | 7-alpine |

### Python 패키지 (정확한 고정 버전은 `uv.lock`)
| 패키지 | 버전 |
|---|---|
| fastapi | 0.139 |
| uvicorn | 0.51 |
| pydantic-settings | 2.14 |
| numpy | 2.5 |
| onnxruntime | 1.27 |
| httpx | 0.28 |
| soxr | 1.1 |
| websockets (dev) | 16.1 |
| sounddevice (dev) | 0.5 |

### 모델 / 외부 API
| 항목 | 값 |
|---|---|
| VAD | Silero VAD v5 (ONNX, CPU) |
| STT | Groq `whisper-large-v3` |
| 오디오 포맷 | 16kHz / 모노 / PCM16 고정 |

> `uv sync`만 하면 위 표와 동일한 버전이 설치됩니다.
> `uv.lock`이 커밋돼 있어야 팀 전체가 같은 버전을 씁니다.

---

## 5. 문제 해결

| 증상 | 해결 |
|---|---|
| `uv` 명령 인식 안 됨 | 터미널 새로 열기 (PATH 갱신) |
| `sttConfigured: false` | `.env`의 `GROQ_API_KEY` 확인 |
| 마이크 안 잡힘 | `uv run python tools/check_mic.py --vad` |
| Docker 안 뜸 | `wsl --install` 후 재부팅 |

자세한 내용은 `README.md` 참고.
