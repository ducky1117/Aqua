# Aqua (Sea-Thru Studio)

수중 사진(RAW/JPG/PNG)과 영상(MP4/MOV)을 물리 기반 **Sea-Thru** 알고리즘으로 보정하는 Python 프로토타입입니다.  
상세 설계와 Rust 이식 로드맵은 [DESIGN.md](DESIGN.md)를 참고하세요.

## 환경 설정

프로젝트 내 `.venv`(Python 3.12 + CUDA PyTorch + `rawpy`)가 이미 구성되어 있습니다.

```powershell
cd C:\ai_temp\Aqua
.venv\Scripts\activate
```

## 빠른 실행

### 1. RAW 선형 신호·히스토그램 검사
```powershell
.venv\Scripts\python.exe scripts\inspect_orf.py P5152803.ORF --color-space raw
```

### 2. 단일 수중 사진 보정 (디버그 맵·커브 포함)
```powershell
.venv\Scripts\python.exe -m seathru_studio image P5152803.ORF `
  -o outputs\P5152803_seathru.jpg `
  --debug-dir outputs\debug_P5152803 `
  --z-min 1.5 --z-max 9.0 --max-gain 6.0 --z-clip 7.5 --matrix-weight 0.35
```

주요 튜닝 옵션:
- `--z-min` / `--z-max`: 장면의 근경·원경 추정 거리(m)
- `--max-gain`: 원거리 Red 채널 최대 증폭 상한 (노이즈 억제)
- `--z-clip`: 감쇠 증폭을 제한할 최대 거리(m)
- `--strength`: 보정 강도 (`0.0 ~ 1.0`, 스트로브·인공광 혼용 시 낮춰서 사용)
- `--near-preserve-z`: 근거리 인공광 피사체 보호 거리(m)
- `--matrix-weight`: 카메라→sRGB 색변환 행렬 블렌딩 비율 (`0.0 ~ 1.0`, 기본 `0.35`)
- `--chroma-denoise`: YCrCb 크로마 노이즈 제거 강도 (`0`이면 비활성화)

### 3. 수중 영상 보정 (FFmpeg 파이프 + 키프레임·EMA 안정화)
```powershell
.venv\Scripts\python.exe -m seathru_studio video input.mp4 `
  -o outputs\restored.mp4 `
  --keyframe-interval 12 --ema-alpha 0.15
```
