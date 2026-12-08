# Aqua — Sea-Thru Studio

> 물리 기반 **Sea-Thru** 알고리즘으로 수중 사진(RAW / JPG / PNG)과 영상(MP4 / MOV)의 산란광(Backscatter)과 거리별 색 감쇠(Attenuation)를 복원하는 **Rust + DirectML GPU + Tauri v2** 데스크톱 스튜디오 & CLI

- **공개 저장소:** https://github.com/ducky1117/Aqua
- **발표 자료 (PPTX, 13슬라이드):** [docs/Aqua_SeaThru_Studio_Presentation.pptx](docs/Aqua_SeaThru_Studio_Presentation.pptx)
- **즉시 테스트용 샘플:** [samples/](samples/) ([안내 문서](samples/README.md))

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

**Aqua — Sea-Thru Studio**는 [Akkaynak & Treibitz (CVPR 2019)의 Sea-Thru 논문](https://openaccess.thecvf.com/content_CVPR_2019/papers/Akkaynak_Sea-Thru_A_Method_for_Removing_Water_From_Underwater_Images_CVPR_2019_paper.pdf)의 물리 영상 형성 모델을 참고하고 단안 깊이 추정(`Depth Anything V2`)을 결합하여 **네이티브 Rust 엔진(`rust_aqua`)**과 **Tauri v2 Windows 데스크톱 앱(`aqua_desktop`)**으로 구현한 프로젝트입니다. 일반 다이버와 개발자가 별도의 Python/CUDA 환경 없이 즉시 고품질 수중 사진·영상을 복원할 수 있도록 제작했습니다.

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

# 샘플 사진 복원 테스트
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

## 4. 프로젝트 구성

```text
Aqua/
├── rust_aqua/          # Rust Sea-Thru 물리 복원 엔진 라이브러리 & aqua-rs CLI
├── aqua_desktop/       # Tauri v2 데스크톱 앱 (Rust 백엔드 + 무빌드 HTML/CSS/JS UI + Windows 패키징)
├── docs/               # 발표 자료 (Aqua_SeaThru_Studio_Presentation.pptx) 및 실행 화면 캡처
├── samples/            # 테스트용 수중 사진(3장) · 영상(1개)
├── tests/              # 프론트엔드·IPC·패키징 계약 테스트 (test_desktop_frontend.py)
└── .github/workflows/  # Windows CI 테스트(ci.yml) 및 GitHub Releases 자동 배포(release.yml)
```

세부 기술 문서는 [aqua_desktop/README.md](aqua_desktop/README.md)와 [rust_aqua/README.md](rust_aqua/README.md)를 참고하세요.

---

## 참고 문헌 (Reference)

- Derya Akkaynak, Tali Treibitz, **"Sea-Thru: A Method for Removing Water From Underwater Images,"** *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.  
  PDF: https://openaccess.thecvf.com/content_CVPR_2019/papers/Akkaynak_Sea-Thru_A_Method_for_Removing_Water_From_Underwater_Images_CVPR_2019_paper.pdf
