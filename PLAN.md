# Aqua (Sea-Thru Studio) — 단계별 개발 및 Codex · Claude 병렬 실행 계획

> **프로젝트 경로**: `C:\ai_temp\Aqua`  
> **진행 방식**: **Phase 1 → Phase 2 → Phase 3 순차 진행**, 각 Phase 내 독립 작업은 **Orca Orchestration**으로 **Codex**와 **Claude**에 병렬 배분  
> **실행 환경**: Windows 11, Python 3.12 (`.venv`), NVIDIA GTX 1060 6GB (CUDA 12.6), FFmpeg 8.1.1, Orca Agents(`codex`, `claude`, `antigravity`)

---

## 0. `Test/` 샘플 데이터 분석 및 테스트 커버리지

현재 보유한 샘플은 실전 수중 촬영의 5가지 핵심 난제를 모두 포함하고 있습니다.

| 샘플 파일 | 포맷 / 스펙 | 장면 특성 | 검증할 핵심 기술 |
|---|---|---|---|
| `P5152803.ORF` | 12MP RAW | 깊은 자연광, 해저면 연속 깊이, 심한 Red 감쇠 | 기본 Sea-Thru 물리 복원·원거리 Red 노이즈 제어 |
| `Test/PB240615.ORF` | 12MP RAW | 근경 산호·바다나리 + 좌측 깊은 블루워터 절벽 | **급격한 깊이 불연속(Bimodal Depth)** 및 배경 경계 처리 |
| `Test/PB240634.ORF` | 12MP RAW | 근접 사슴뿔산호 + 자리돔, 강한 청록색 | **근거리·좁은 깊이 구간**에서의 안정적 피팅 |
| `Test/PB240667.ORF` | 12MP RAW | 밝은 얕은 산호초 + 어군 + 다이버 + 상단 블루워터 | **블루워터 배경 보호**, 부분 적색광·하이라이트 롤오프 |
| `Test/2025.08.26 말라파스쿠아 환도상어.mp4` | 1080p 29.97fps bt709 (114.7s, 3,437f) | 외해 블루워터 + 이동 피사체(환도상어) | **시간축 깜빡임(Flicker) 억제**, 키프레임 보간, GPU 속도 |
| `Test/2025.08.28 말라파스쿠아 환도상어.mp4` | 1080p 29.97fps bt709 (137.1s, 4,110f) | 외해 블루워터 + 환도상어 (2일차 컷) | **장면 변화·카메라 패닝** 시 EMA 안정화 및 오디오 보존 |

---

## 1. 멀티 에이전트 협업 원칙 (충돌 및 VRAM 경합 방지)

- **Coordinator (Antigravity)**:
  - `orca orchestration`으로 Task DAG 및 worktree 관리
  - **GTX 1060 6GB VRAM 경합 방지**: GPU 모델 추론·배치 렌더링은 워커들이 동시에 돌리지 않고, 각 Phase 말미의 **통합 게이트(Gate)**에서 Coordinator가 일괄 실행·시각 검증
  - 워커 산출물 코드 리뷰, 브랜치 병합, 사용자 확인(Gate) 후 다음 Phase 개시
- **Codex (알고리즘 · 수치 최적화 · 영상 엔진 · Rust 코어)**:
  - 물리 수식 튜닝, 깊이/후방산란 안정화, FFmpeg/시간축 보간, Rust(`rawler`/`ort`/`rayon`) 구현 담당
- **Claude (프리뷰 UI · QA/계측 도구 · ONNX 변환 · 검증 하네스)**:
  - 실시간 비교 프리뷰 UI, 영상 깜빡임 계측/스플릿 영상 도구, ONNX 내보내기 및 Python↔Rust 정합성 테스트 담당
- **파일 소유권 분리**: 같은 Phase에서 Codex와 Claude는 서로 겹치지 않는 디렉터리/파일만 수정하여 병합 충돌을 원천 차단

---

## 2. Phase 0 — 사전 준비 (Coordinator 단독, ~3분)

Orca 병렬 worktree를 안전하게 운영하기 위한 최소 준비 단계입니다.

1. `C:\ai_temp\Aqua`에 `git init` 및 초기 커밋 생성
   - `.gitignore`에 `Test/`, `*.mp4`, `*.mov`, `outputs/`, `.venv/` 추가하여 대용량 미디어·가상환경이 브랜치 복제 시 복사되지 않도록 설정 (워커는 절대경로 `C:\ai_temp\Aqua\Test\...`로 읽기 전용 참조)
2. `Test/` 내 RAW 3종(`PB240615`, `PB240634`, `PB240667`)에 `scripts/inspect_orf.py` 일괄 실행해 Red 채널 잔존 신호 기준표 작성

---

## 3. Phase 1 — 사진 화질 정밀 튜닝 + 실시간 프리뷰 UI

```mermaid
flowchart LR
    P0["Phase 0: Git 초기화 & RAW 4종 신호 분석"] --> C1["Codex: 코어 화질·블루워터 알고리즘 개선"]
    P0 --> L1["Claude: 실시간 슬라이더 프리뷰 UI 구축"]
    C1 --> G1["Gate 1: 병합 + RAW 4종 GPU 배치 테스트 & 시각 검수"]
    L1 --> G1
```

### 병렬 작업 A — Codex (`seathru_studio/core_seathru/`, `seathru_studio/depth_engine/`, `scripts/batch_eval.py`)
- **블루워터/원거리 보호**: `PB240615`, `PB240667`처럼 배경에 열린 바닷물이 있을 때 원거리 영역이 탁한 적갈색/마젠타로 변하지 않도록 거리 기반 채도 감쇠(far-field desaturation) 및 `z_clip` 자동/수동 제어 보강
- **대비·계조 개선**: `postprocess.py`에 선택적 소프트 S-커브 대비, 하이라이트 보호, `PB240634`(근거리) 대응 안정화
- **배치 평가 스크립트**: `scripts/batch_eval.py` 작성 — 4종 RAW를 일괄 처리하고 전/후 비교 몽타주 + 파라미터 요약표 생성
- **완료 증거**: 단위 테스트 통과 + 합성/샘플 검증 로그

### 병렬 작업 B — Claude (`seathru_studio/ui/`)
- **로컬 웹 프리뷰 UI** (`seathru_studio/ui/preview_app.py`, 내장 HTTP 또는 경량 FastAPI/HTML5 Canvas — 추가 무거운 GUI 의존성 최소화):
  - `Test/` 및 루트 사진 선택 드롭다운
  - **Depth + Backscatter/Attenuation 피팅 결과 캐싱** → `max_gain`, `z_clip`, `strength`, `near_preserve_z`, `matrix_weight`, `chroma_denoise`, `wb_mode` 슬라이더 조작 시 **0.3초 이내 실시간 재렌더링**
  - 전/후 드래그 비교 슬라이더(Before/After Curtain) + 현재 파라미터 JSON 프리셋 저장/불러오기
- **완료 증거**: UI 서버 기동 및 API/렌더 응답 확인 (Orca 브라우저 스크린샷 검증 가능)

### Gate 1 (Coordinator + 사용자 확인)
- Codex · Claude 브랜치 병합 후 4종 RAW(`P5152803`, `PB240615`, `PB240634`, `PB240667`) 일괄 실행 및 비교 이미지 검수
- **승인 기준**: 4개 장면 모두 과도한 마젠타 노이즈·블루워터 깨짐 없이 자연스럽게 복원되고, 프리뷰 UI에서 파라미터 조절이 정상 동작

---

## 4. Phase 2 — 수중 영상 파이프라인 검증 (`Test/*.mp4`)

```mermaid
flowchart LR
    G1["Gate 1 승인 (사진 파라미터 확정)"] --> C2["Codex: 영상 시간축 안정화 & GPU 가속 고도화"]
    G1 --> L2["Claude: 영상 QA 도구 & 테스트 클립/비교 렌더러"]
    C2 --> G2["Gate 2: 환도상어 10~15초 클립 검증 → 전체 영상 테스트"]
    L2 --> G2
```

### 병렬 작업 A — Codex (`seathru_studio/video_pipeline/`, `seathru_studio/io_layer/video_io.py`)
- **진정한 키프레임 선형 보간**: 현재 키프레임 계단식 갱신(hold)에서 **키프레임 $t_k \leftrightarrow t_{k+1}$ 사이 파라미터 선형 보간** 구조(2-pass 또는 슬라이딩 버퍼)로 업그레이드하여 키프레임 전환 시 미세 점프 제거
- **깊이 맵 시간축 안정화**: 연속 프레임 간 깊이 맵 EMA/저역통과 평활화 추가 (외해 블루워터에서 Depth Anything V2 깊이 떨림 억제)
- **BT.709 입출력 및 속도 최적화**: 1080p30 영상이 GTX 1060 6GB에서 실용 속도로 돌도록 깊이 추론 해상도 조절, 불필요한 CPU↔GPU 복사 제거, 진행률/ETA·FPS 리포트 추가

### 병렬 작업 B — Claude (`scripts/video_qa.py`)
- **테스트 클립 추출기**: 357MB/427MB 원본에서 대표 구간 10~15초 클립(환도상어 근접 + 블루워터 패닝 구간)을 무손실 스트림 복사(`-c copy`)로 추출해 빠른 반복 테스트 지원
- **시간축 깜빡임(Temporal Flicker) 계측기**: 원본 vs 보정 영상의 프레임 간 CIE Lab $\Delta E$ 표준편차·채널 평균 변동 그래프(`flicker_report.png`) 자동 산출
- **좌우 분할(Split-Screen) 비교 영상 생성기**: FFmpeg `hstack` + 원본/보정 라벨 오버레이 비교 MP4 생성

### Gate 2 (Coordinator + 사용자 확인)
- 1단계: `2025.08.26`, `2025.08.28` 환도상어 영상 각 10~15초 클립으로 테스트 → 좌우 비교 영상 + Flicker 계측 그래프 검수
- 2단계: 안정성 확인 후 원하는 전체 영상 처리 및 **Python 레퍼런스 파이프라인 사양 동결**

---

## 5. Phase 3 — Rust 본체 이식 준비 및 CLI 프로토타입

```mermaid
flowchart LR
    G2["Gate 2 승인 (Python 레퍼런스 동결)"] --> Prep3["사전 확인: rustup / cargo 설치"]
    Prep3 --> L3["Claude: Depth Anything V2 ONNX 변환 & 골든 검증셋"]
    Prep3 --> C3["Codex: rust_aqua/ Cargo CLI 코어 구현"]
    L3 --> G3["Gate 3: Python vs Rust 화질(PSNR/SSIM)·속도 벤치마크"]
    C3 --> G3
```

### 사전 확인 (Coordinator)
- 현재 시스템에 `rustc`/`cargo` 미설치 상태 → `winget` 또는 `rustup-init`으로 안정판 Rust 툴체인 설치 확인

### 병렬 작업 A — Claude (`scripts/export_depth_onnx.py`, `tests/parity/`)
- **ONNX 모델 변환 및 검증**: `Depth-Anything-V2-Small-hf`를 `.onnx`(FP32/FP16)로 내보내고, Python `onnxruntime` DirectML/CUDA 추론 결과와 PyTorch 결과 오차 검증
- **골든 레퍼런스 픽스처 생성**: `P5152803.ORF` 등 대표 샘플의 단계별 중간 배열(Linear RGB, Depth, Backscatter, Illuminant, Recovered, Final sRGB)과 `tests/parity/compare_py_rust.py`(PSNR, SSIM, 최대 채널 오차 리포트) 구축

### 병렬 작업 B — Codex (`rust_aqua/`)
- 독립 Cargo 프로젝트 `C:\ai_temp\Aqua\rust_aqua\` 구축:
  - `rawler` 기반 `.ORF` 선형 RGB 디코딩 (센서 원색 `raw` 유지 + 카메라 색변환 행렬 추출)
  - `ort` 기반 ONNX Runtime(DirectML / CUDA) 단안 깊이 추론
  - 시그모이드 변수 치환을 적용한 bounded Levenberg-Marquardt 후방 산란·감쇠 피팅
  - `rayon` 멀티스레드(1/4 해상도 + Guided Filter) 국소 조도 맵 추정
  - 단일 이미지 CLI (`aqua-rs image P5152803.ORF -o out.jpg`) 완성

### Gate 3 (Coordinator + 사용자 확인)
- `rust_aqua` 빌드 및 `P5152803.ORF` + `Test/*.ORF` 실행
- Python 프로토타입 대비 **PSNR/SSIM 정합성** 및 **처리 시간(초)** 벤치마크 비교 리포트 제출

---

## 6. 작업 시작 전 확인 사항

1. **Git 초기화**: `C:\ai_temp\Aqua`에 `git init`을 수행하고 대용량 `Test/` 파일과 `outputs/`는 `.gitignore` 처리해도 괜찮을까요?
2. **Phase 1 프리뷰 UI 형태**: 브라우저로 여는 **경량 로컬 웹 UI**(추천 — 별도 무거운 Qt 설치 불필요, 전/후 커튼 슬라이더 구현 용이)로 진행할까요, 아니면 **PySide6 데스크톱 창**을 원하시나요?
3. **Phase 3 Rust 툴체인**: Phase 3 시점에 `rustup`(`rustc`/`cargo`) 설치를 진행해도 괜찮을까요?
