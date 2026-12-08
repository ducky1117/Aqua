# Aqua — Sea-Thru Studio

수중 사진(RAW / JPG / PNG)과 영상(MP4 / MOV)의 수중 산란광(backscatter)과 거리별 색 감쇠(attenuation)를 물리 기반 **Sea-Thru** 모델로 복원하는 **Rust + Tauri v2** 데스크톱 스튜디오 및 CLI입니다.

## 주요 기능

- **사진 보정 (Photo Studio)**
  - RAW(`.ORF`, `rawler` 선형 센서 디코딩) 및 JPG / PNG 지원
  - ONNX Runtime(**DirectML GPU** / CPU 자동 폴백) 기반 단안 깊이 추정 (`Depth Anything V2`)
  - Before / After 커튼 슬라이더, 깊이 맵 보기, 100% 확대, 실시간 2단계 렌더링(드래그 중 draft → 정지 후 preview)
  - 12개 물리·후처리 슬라이더, 기본/사용자 프리셋(*Deep Reef*, *Open Bluewater*, *Close-up Coral*), 풀해상도 내보내기
- **영상 복원 (Video Studio)**
  - 키프레임 선형 보간 + 모션 인식 깊이/톤 EMA 시간 안정화(깜빡임·색 튐 억제)
  - FFmpeg 파이프 기반 H.264 출력, 원본 오디오 복사 및 BT.709 색공간 메타데이터 유지
  - `10초 미리보기 테스트` / 전체 복원, 진행률·FPS·ETA 실시간 표시, 작업 취소
  - 원본 vs 복원 동기화 비교 플레이어 (HEVC / 10-bit 원본 자동 H.264 미리보기 프록시 생성 및 캐시)
- **일괄 처리 & CLI**
  - 여러 장의 수중 사진을 동일한 파라미터 또는 프리셋으로 일괄 복원
  - 독립 실행형 Rust CLI(`aqua-rs`)로 사진·영상 파이프라인 직접 실행

## 설치 및 요구 사항 (Windows x64)

[GitHub Releases](https://github.com/ducky1117/Aqua/releases)에서 최신 빌드를 내려받아 바로 실행할 수 있습니다.

| 배포 파일 | 용도 |
|---|---|
| `Aqua-Sea-Thru-Studio_*_x64-setup.exe` | Windows 설치 마법사 (NSIS, 권장) |
| `Aqua-Sea-Thru-Studio_*_x64_en-US.msi` | MSI 설치 패키지 |
| `Aqua-Studio-Portable-win64.zip` | 무설치 포터블 (압축 해제 후 `aqua-studio.exe` 실행) |
| `SHA256SUMS.txt` | 파일 무결성 검증용 SHA-256 체크섬 |

### 요구 사항
- **OS:** Windows 10 / 11 x64 (WebView2 런타임, Windows 11 기본 내장)
- **GPU 가속 (선택):** DirectX 12 지원 GPU (NVIDIA / AMD / Intel — DirectML 자동 사용, 미지원 시 CPU 폴백)
- **깊이 추정 모델 (필수):** `depth_anything_v2_small.onnx`와 `depth_anything_v2_small.meta.json`을 실행 파일 옆 `models\` 폴더에 두거나, 앱 내 **일괄 처리 & 설정 → 모델 파일 선택 (.onnx)**에서 지정
- **FFmpeg (영상 복원 시 필요):** `ffmpeg.exe`, `ffprobe.exe`가 `PATH`에 있어야 합니다 (`winget install Gyan.FFmpeg`). 사진 보정과 일괄 사진 복원은 FFmpeg 없이 동작합니다.

## 프로젝트 구성

```text
Aqua/
├── rust_aqua/          # Rust Sea-Thru 물리 복원 엔진 라이브러리 & aqua-rs CLI
├── aqua_desktop/       # Tauri v2 데스크톱 앱 (Rust 백엔드 + 무빌드 HTML/CSS/JS UI + Windows 패키징)
├── samples/            # 메타데이터·개인정보가 제거된 테스트용 수중 사진(3장)·영상(1개)
└── .github/workflows/  # Windows CI 테스트 및 GitHub Releases 자동 빌드/배포
```

세부 문서는 [aqua_desktop/README.md](aqua_desktop/README.md)와 [rust_aqua/README.md](rust_aqua/README.md)를 참고하세요.

## 소스에서 빌드 및 실행

필수 도구: Rust stable (MSVC), Visual Studio C++ Build Tools, Node.js 20+

### 1. 데스크톱 앱 (Tauri v2)

```powershell
cd aqua_desktop
npm install
npx tauri dev
```

Windows 배포 파일(NSIS `.exe`, `.msi`, Portable `.zip`, `SHA256SUMS.txt`) 일괄 생성:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1
```

### 2. 독립 실행 CLI (`aqua-rs`)

```powershell
# DirectML GPU 지원 릴리스 빌드
cargo build --release --manifest-path rust_aqua/Cargo.toml --features directml

# 단일 사진 복원
rust_aqua\target\release\aqua-rs.exe image photo.ORF -o restored.png `
  --model models\depth_anything_v2_small.onnx --provider directml

# 수중 영상 복원
rust_aqua\target\release\aqua-rs.exe video dive.mp4 -o dive_seathru.mp4 `
  --model models\depth_anything_v2_small.onnx --provider directml
```

### 3. 테스트

```powershell
cargo test --manifest-path rust_aqua/Cargo.toml --features directml
cargo test --manifest-path aqua_desktop/src-tauri/Cargo.toml
node --check aqua_desktop/frontend/app.js
```

## 릴리스 배포 (GitHub Actions)

`v*` 형식의 태그를 푸시하면 `.github/workflows/release.yml`이 Windows 러너에서 테스트·빌드·패키징을 수행하고 GitHub Release에 아티팩트를 자동 업로드합니다.

```powershell
git tag v0.2.0
git push origin v0.2.0
```
