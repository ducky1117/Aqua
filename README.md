# Aqua — Sea-Thru Studio

> 물리 기반 **Sea-Thru** 알고리즘으로 수중 사진(RAW / JPG / PNG)과 영상(MP4 / MOV)의 산란광(Backscatter)과 거리별 색 감쇠(Attenuation)를 복원하는 **Rust + DirectML GPU + Tauri v2** 데스크톱 스튜디오 & CLI

- **공개 저장소:** https://github.com/ducky1117/Aqua
- **발표 자료 (PPTX, 13슬라이드):** [docs/Aqua_SeaThru_Studio_Presentation.pptx](docs/Aqua_SeaThru_Studio_Presentation.pptx)
- **즉시 테스트용 샘플 (개인정보·메타데이터 제거 완료):** [samples/](samples/) ([안내 문서](samples/README.md))

---

## 실행 화면 미리보기

### 1. 사진 보정 (Photo Studio) — 실시간 Before/After 커튼 비교 & 12개 물리 슬라이더
![Photo Studio](docs/images/photo_studio.png)

### 2. 영상 복원 (Video Studio) — 말라파스쿠아 환도상어 1080p 동기화 비교 플레이어
![Video Studio](docs/images/video_studio.png)

### 3. 일괄 처리 & 설정 (Batch & Settings) — RAW 일괄 큐 및 DirectML · ONNX · FFmpeg 진단
![Batch and Settings](docs/images/batch_settings.png)

---

## 1. 프로젝트 개요 및 기획 의도

수중 촬영물은 수심과 피사체 거리에 따라 적색(Red) 파장이 지수적으로 감쇠하고, 카메라와 피사체 사이의 부유물이 푸른 산란광(Backscatter)을 덧씌웁니다. 단순 화이트밸런스나 LUT 필터는 **거리(Depth)를 고려하지 못해** 근경은 과도하게 붉어지고 원경 바다는 보라색 노이즈로 무너집니다.

**Aqua — Sea-Thru Studio**는 단안 깊이 추정(`Depth Anything V2`)과 Sea-Thru(CVPR 2019) 물리 방정식을 **네이티브 Rust 엔진(`rust_aqua`)**과 **Tauri v2 Windows 데스크톱 앱(`aqua_desktop`)**으로 구현해, 일반 다이버와 개발자가 별도의 Python/CUDA 환경 없이 즉시 고품질 수중 사진·영상을 복원할 수 있도록 제작했습니다.

---

## 2. 주요 기능

- **사진 보정 (Photo Studio)**
  - `.ORF` RAW 센서 선형 디코딩(`rawler`) 및 JPG / PNG 지원
  - ONNX Runtime(**DirectML GPU** / CPU 자동 폴백) 기반 단안 깊이 추정(`Depth Anything V2 Small`)
  - 3-Tier `PhotoCache` (`full` / `preview 1280px` / `draft 640px`) + 2단계 실시간 렌더링(드래그 중 `draft` 중앙값 **35.96 ms** → 멈춤 후 `preview` **83.18 ms**)
  - Before/After 커튼 슬라이더, 깊이 맵(Inferno) 보기, 12개 파라미터 슬라이더, 기본/사용자 프리셋, 풀해상도 저장, 파일 닫기(`Ctrl+W` / 필름스트립 `×` / `모두 닫기` + `PhotoCache` 즉시 해제)
- **영상 복원 (Video Studio)**
  - 키프레임 선형 보간(15프레임 간격) + 모션 인식 깊이 EMA(`depth_ema=0.25`) + 피사체 톤 EMA(`tone_ema=0.08`)
  - 물리 감쇠 순서 제약($\beta_R \ge \beta_G \ge \beta_B$)으로 수면 청색 색조 출렁임 억제
  - FFmpeg 파이프 기반 H.264 출력, `-fps_mode passthrough` 정확 프레임 동기화, BT.709 색공간 및 원본 오디오(`-shortest`) 유지
  - `10초 미리보기 테스트` / 전체 복원, 진행률·FPS·ETA 실시간 표시, 작업 취소
  - **HEVC / 10-bit 원본 자동 H.264 미리보기 프록시**(`-hwaccel auto` 로컬 캐시) 및 원본 vs 복원 동기화 비교 플레이어
- **일괄 처리 & CLI**
  - 여러 장의 수중 사진을 동일한 파라미터 또는 프리셋으로 일괄 복원
  - 독립 실행형 Rust CLI(`aqua-rs.exe`)로 사진·영상 파이프라인 스크립트 자동화 지원

### 정량 성능 요약 (GTX 1060 6GB · Windows x64 실측)

| 항목 | Python GPU 기준 | 최종 Rust (`aqua-rs` / `aqua-studio`) | 개선 효과 |
|---|---:|---:|---|
| 12MP RAW 4장 평균 처리 | 16.69 s | **9.81 s (CPU) / 10.49 s (DirectML)** | **1.70× 가속** (`recover+post` 4.08×) |
| 1080p 영상 2종 (320프레임) | 0.84 ~ 0.88 fps | **2.46 ~ 2.47 fps (DirectML)** | **2.8 ~ 2.9× 가속**, 320/320 정확 동기화 |
| 오픈워터 색 안정성 (`shark_0826`) | 청색 Hue std 6.37° | **1.49°** (`dark_magenta 0.00%`) | 색 흔들림 **76% 감소** |
| 데스크톱 슬라이더 반응 속도 | — | **35.96 ms (`draft`) / 83.18 ms (`preview`)** | 실시간 인터랙티브 튜닝 |

---

## 3. 실행 환경 설정 및 구동 명령어

### 사전 요구 사항 (Windows 10 / 11 x64)
- **런타임 (실행만 할 경우):** Windows WebView2(Windows 11 기본 내장), DirectX 12 GPU(DirectML 가속, 미지원 시 CPU 자동 폴백)
- **깊이 추정 모델 (필수):** `depth_anything_v2_small.onnx` 및 `depth_anything_v2_small.meta.json`을 실행 파일 옆 `models\` 폴더에 배치하거나 앱 내 **일괄 처리 & 설정 → 모델 파일 선택 (.onnx)**으로 지정
- **FFmpeg (영상 복원 시 필요):** `ffmpeg.exe`, `ffprobe.exe`를 `PATH`에 설치 (`winget install Gyan.FFmpeg`)
- **소스 빌드 도구:** Rust stable 1.92+ (MSVC), Visual Studio C++ Build Tools, Node.js 20+

### 패키지 의존성 목록
- **Rust 코어 엔진:** [rust_aqua/Cargo.toml](rust_aqua/Cargo.toml) · [rust_aqua/Cargo.lock](rust_aqua/Cargo.lock) (`rawler`, `ort 2.0`, `rayon`, `nalgebra`, `image`, `clap`, `serde`)
- **Tauri v2 데스크톱 백엔드:** [aqua_desktop/src-tauri/Cargo.toml](aqua_desktop/src-tauri/Cargo.toml) · [aqua_desktop/src-tauri/Cargo.lock](aqua_desktop/src-tauri/Cargo.lock) (`tauri 2`, `rfd`, `base64`, `rust_aqua`)
- **Tauri CLI (Node):** [aqua_desktop/package.json](aqua_desktop/package.json) · [aqua_desktop/package-lock.json](aqua_desktop/package-lock.json) (`@tauri-apps/cli ^2`)
- **CI 프론트엔드 계약 테스트 (Python):** `PyYAML` ([.github/workflows/ci.yml](.github/workflows/ci.yml))

### 빠른 실행 — 데스크톱 앱 (`aqua-studio`)

```powershell
# 1) 개발 모드 실행
cd aqua_desktop
npm install
npx tauri dev

# 2) Windows 배포 파일 일괄 빌드 (NSIS .exe + .msi + Portable ZIP + SHA256SUMS.txt)
cd ..
powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1
```

> 앱 실행 후 **사진 보정 → 폴더 열기 → `samples`**, 또는 **영상 복원 → 영상 선택 → `samples/thresher_shark_sample.mp4`**로 즉시 테스트할 수 있습니다.

### 빠른 실행 — 독립 CLI (`aqua-rs`) & 샘플 테스트

```powershell
# DirectML GPU 지원 릴리스 빌드
cargo build --release --manifest-path rust_aqua/Cargo.toml --features directml

# 샘플 사진 복원 테스트 (개인정보 제거 완료 샘플)
rust_aqua\target\release\aqua-rs.exe image samples\reef_feather_star.jpg -o outputs\reef_restored.jpg `
  --model models\depth_anything_v2_small.onnx --provider directml

# 샘플 영상 복원 테스트 (6초 720p 환도상어)
rust_aqua\target\release\aqua-rs.exe video samples\thresher_shark_sample.mp4 -o outputs\shark_restored.mp4 `
  --model models\depth_anything_v2_small.onnx --provider directml
```

### 자동화 테스트 실행

```powershell
cargo test --manifest-path rust_aqua/Cargo.toml --features directml
cargo test --manifest-path aqua_desktop/src-tauri/Cargo.toml
node --check aqua_desktop/frontend/app.js
python -m unittest tests/test_desktop_frontend.py -v
```

---

## 4. 핵심 프롬프트 및 LLM·스킬 활용 전략

본 프로젝트는 **코디네이터(설계·통합·정량 게이트)**와 **병렬 워커(Codex: Rust 코어/백엔드, Claude: 프론트엔드/QA/패키징)**를 조합한 멀티-에이전트 워크플로로 개발했습니다.

### 단계별 핵심 프롬프트 요약

| 단계 | 핵심 프롬프트 의도 | 적용 스킬 · 도구 | 산출물 |
|---|---|---|---|
| **1. 물리 복원 고도화** | *"수중 RAW 4종에서 오픈워터 보라색 변색과 암반 적갈색 왜곡을 물리 모델(산란광 캡·WB 순서·원거리 보호)로 개선하고 정량 비교해줘"* | `superpowers` (`brainstorming`, `writing-plans`) | Sea-Thru v3 물리 모델 확정 |
| **2. Rust 엔진 & 병렬화** | *"Python 의존성 없는 독립 Rust 엔진으로 이식하고 Rayon 결정론적 LM 병렬화, DirectML GPU 가속, FFmpeg 영상 모드를 구현해줘"* | `orchestration`, `orca-cli` (Worktree 병렬 개발) | `rust_aqua` (사진 1.7×, 영상 2.9× 가속) |
| **3. 데스크톱 GUI & 배포** | *"3-Tab 다크 스튜디오 Tauri v2 데스크톱 GUI를 설계하고 Windows NSIS/MSI/Portable 패키징 및 GitHub Releases 자동화를 반영해줘"* | `orchestration`, Contract-First IPC 테스트 | `aqua_desktop`, `.github/workflows/` |
| **4. 실사용 디버깅 & UX** | *"팔라우 GoPro 영상 실행 스크린샷의 검은 플레이어·FFmpeg 오표시·진행률 잘림 문제를 원인 규명 후 해결하고, 사진 닫기 기능을 추가해줘"* | `superpowers` (`systematic-debugging`, `verification-before-completion`) | CSP·HEVC 자동 프록시·타임라인 동기화·`close_photo` |
| **5. 자동 캡처 & 공개 정리** | *"최신 `aqua-studio.exe` 3개 탭을 직접 실행·캡처해 발표 자료(PPTX)를 작성하고, 테스트 샘플과 스크린샷의 개인정보를 완전히 제거해줘"* | `agent-desktop` MCP, `python-pptx`, PowerPoint COM | 13슬라이드 PPTX, 무메타 `samples/` |

---

## 5. 주요 문제 해결 (디버깅) 과정 요약

| 발견된 문제 | 근본 원인 | 해결 조치 및 검증 결과 |
|---|---|---|
| **오픈워터 보라색 변색 & 암반 적갈색 왜곡** | 산란광 과다 차감으로 Green 채널 0 클리핑 + WB 이전 원경 블렌딩 | 크로마 안전 차감(`88%` 캡), 피사체 전용 WB 후 오픈워터 블렌딩, 양수-Cr 원거리 억제 적용 |
| **복원 영상 +16프레임(+0.55초) 싱크 밀림** | GoPro MP4의 0이 아닌 시작 PTS를 FFmpeg 디코더가 앞 프레임 복제로 채움 | `-fps_mode passthrough` + `-shortest` 오디오 복사 적용 → **`320 / 320` 프레임 100% 일치** |
| **수면 햇빛 구간 청색 색조 출렁임** | 8-bit 영상 피팅에서 $\beta_B > \beta_G$ 물리 역전 발생 | 전 픽셀 유효 감쇠 순서($\beta_R \ge \beta_G \ge \beta_B$) 강제 + 톤 EMA → **청색 Hue std `6.37° → 1.49°`** |
| **비교 플레이어 검은 화면 & `FFmpeg 미설치` 오표시** | Windows WebView2 자산 출처(`http://asset.localhost`) CSP 누락 + 백엔드 키(`ffmpeg_found`) 불일치 | [tauri.conf.json](aqua_desktop/src-tauri/tauri.conf.json) CSP 허용, 키 매핑 보정, 진행률 2×2 레이아웃 개편 (`ea23ca0`) |
| **GoPro 원본만 검고 `0:12 / 0:54` 타임라인 불일치** | GoPro 원본이 **HEVC + AAC(54초)**라 WebView2가 오디오만 열어 `videoWidth = 0`인 채 마스터로 잡힘 | `prepare_video_preview` 구현(`-hwaccel auto` H.264 프록시 2.1초 자동 캐시) + `videoWidth > 0` 검사 및 복원 클립 기준(`0:10`) 동기화 (`8beee1b`) |
| **병렬 머지 IPC 충돌 & 사진 메모리 누적** | 프론트 중복 alias 키 전송으로 `serde` 거부 + 사진 닫기 기능 부재 | IPC 구조체·요청 정합화(`2352ce3`) + `close_photo` (`PhotoCache` 즉시 해제) 및 `Ctrl+W`/필름스트립 `×` 추가 (`0cd50bc`) |

---

## 6. 프로젝트 구성

```text
Aqua/
├── rust_aqua/          # Rust Sea-Thru 물리 복원 엔진 라이브러리 & aqua-rs CLI
├── aqua_desktop/       # Tauri v2 데스크톱 앱 (Rust 백엔드 + 무빌드 HTML/CSS/JS UI + Windows 패키징)
├── docs/               # 발표 자료 (Aqua_SeaThru_Studio_Presentation.pptx) 및 실행 화면 캡처
├── samples/            # 개인정보·메타데이터 제거 완료 테스트용 수중 사진(3장) · 영상(1개)
├── tests/              # 프론트엔드·IPC·패키징 계약 테스트 (test_desktop_frontend.py)
└── .github/workflows/  # Windows CI 테스트(ci.yml) 및 GitHub Releases 자동 배포(release.yml)
```

세부 기술 문서는 [aqua_desktop/README.md](aqua_desktop/README.md)와 [rust_aqua/README.md](rust_aqua/README.md)를 참고하세요.

---

## 7. 릴리스 배포 (GitHub Actions)

`v*` 형식의 태그를 푸시하면 [.github/workflows/release.yml](.github/workflows/release.yml)이 Windows 러너에서 테스트·빌드·패키징을 자동 수행하고 [GitHub Releases](https://github.com/ducky1117/Aqua/releases)에 NSIS `.exe`, `.msi`, Portable `.zip`, `SHA256SUMS.txt`를 게시합니다.

```powershell
git tag v0.2.0
git push origin v0.2.0
```
