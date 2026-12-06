# Aqua (Sea-Thru Studio) — 수중 사진·영상 보정 프로그램 설계 문서

> **프로젝트 경로**: `C:\ai_temp\Aqua`  
> **개발 전략**: **전략 A** — Python 프로토타입으로 물리 모델·파라미터·화질을 검증한 뒤, 확정된 파이프라인을 Rust(`ort` + `rawler` + `rayon`/`wgpu` + `egui`/Tauri)로 이식

---

## 1. 참고 자료 및 프로젝트 목표

- **원논문**: D. Akkaynak & T. Treibitz, *Sea-Thru: A Method for Removing Water From Underwater Images*, CVPR 2019 ([PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Akkaynak_Sea-Thru_A_Method_for_Removing_Water_From_Underwater_Images_CVPR_2019_paper.pdf))
- **강연 영상**: Tali Treibitz, Sea-Thru 설명 ([YouTube](https://www.youtube.com/watch?v=-sdGCvSfWFk))
- **참고 구현체**: [Teragion/Sea-Thru-Impl](https://github.com/Teragion/Sea-Thru-Impl)

원논문은 선형(Linear) RAW 단일 이미지와 다중 촬영 SfM(Structure from Motion)으로 구한 실제 거리 맵($z$)을 전제로 한다.  
본 프로젝트(**Aqua**)는 일반 수중 사진(RAW/JPG)과 영상(MP4/MOV) 모두를 실용적으로 보정할 수 있도록 **단안 깊이 추정**, **색공간 선형화**, **GPU/벡터 가속**, **영상 시간축 안정화(Temporal Stabilization)**를 결합한 파이프라인을 구축한다.

---

## 2. 핵심 물리 모델 및 5단계 파이프라인

Sea-Thru는 대기 안개 제거 모델과 달리, **직접 신호($D_c$)의 감쇠 계수 $\beta_c^D(z)$**와 **후방 산란($B_c$)의 감쇠 계수 $\beta_c^B$**를 분리하고, 특히 $\beta_c^D(z)$가 거리 $z$에 따라 변하는 수정 수중 영상 형성 모델을 사용한다.

$$I_c = J_c \cdot e^{-\beta_c^D(z)\cdot z} + B_c^\infty \cdot \left(1 - e^{-\beta_c^B \cdot z}\right)$$

### Stage 1. 선형화(Linearization) 및 깊이 맵($z$) 생성
- Sea-Thru 수식은 빛의 세기에 선형 비례하는 공간에서만 성립한다.
  - **RAW (`.ORF`, `.DNG`, `.ARW` 등)**: `rawpy` 선형 디모자이킹 (`gamma=(1, 1)`, `no_auto_bright=True`, `use_camera_wb=False`, `user_wb=[1,1,1,1]`, `output_bps=16`, **`output_color=rawpy.ColorSpace.raw`**).
    - > **실측 주의사항 (`P5152803.ORF`)**: Unity WB 상태에서 `ColorSpace.sRGB`를 적용하면 카메라→sRGB 색변환 행렬의 음수 계수(`-G` 항)가 약한 수중 Red 신호를 모두 음수로 만들어 `0.00000`으로 100% 클리핑된다. 따라서 반드시 **센서 원색 선형 공간(`ColorSpace.raw`)**에서 Sea-Thru 물리 복원을 먼저 수행해야 한다.
  - **일반 이미지/영상 (sRGB / Rec.709 / Log)**: 역감마(EOTF) 변환으로 `[0.0, 1.0]` 선형 공간 복원.
  - **단안 깊이 추정용 프리뷰**: Depth Anything V2는 일반 sRGB 이미지에 학습되어 있으므로, RAW 입력 시 감마·노출이 적용된 sRGB 프리뷰를 깊이 추정기에 별도 입력한다.
- **깊이 맵 추정**:
  - 단일 이미지: **Depth Anything V2** (상대 Disparity → 물리 거리 범위 $[z_{\min}, z_{\max}]$ 스케일링 + 스무딩).
  - 영상: **Video Depth Anything** 또는 Optical Flow 기반 시간축 스무딩.

### Stage 2. 후방 산란($B_c$) 추정 및 제거
- 거리 맵 $z$를 `n_bins`(예: 8~10개) 구간으로 분할하고, 각 구간에서 가장 어두운 **하위 1% 픽셀**을 추출한다 ($J_c \approx 0$ 가정).
- 추출된 점들에 비선형 최소자승법(`scipy.optimize.curve_fit`, 멀티스타트 + bounds)으로 아래 모델을 피팅하여 $(B_c^\infty, \beta_c^B, J_c', \beta_c^{D'})$를 추정한다.

$$\hat{B}_c(z) = B_c^\infty \left(1 - e^{-\beta_c^B z}\right) + J_c' e^{-\beta_c^{D'} z}$$

- 직접 신호 분리: $D_c = \max(I_c - \hat{B}_c(z), \delta)$ (음수 클램핑).

### Stage 3. 국소 조도 맵(Local Illuminant Map, $E_c$) 추정
- 4-연결 이웃 중 깊이 차이가 임계값 $\epsilon$ 이하인 픽셀끼리만 반복적으로 공간 평균 색상을 계산한다 (Local Space Average Color).
- **성능 최적화**:
  - PyTorch GPU 텐서 시프트(`F.pad` + 슬라이싱)로 완전 벡터화.
  - $1/4$ 해상도로 다운샘플링해 반복 추정 후, **Guided Filter**(또는 Bilateral Upsampling)로 원본 해상도 복원 → 화질 저하 없이 10배 이상 가속.

### Stage 4. 거리 의존 감쇠 계수($\beta_c^D(z)$) 피팅 및 장면 복원
- 추정된 조도 맵 $\hat{E}_c(z)$로부터 초기 감쇠 계수 $\hat{\beta}_c^D(z) = -\log(\hat{E}_c(z)) / z$를 산출하고, 2항 지수 모델에 피팅한다.

$$\beta_c^D(z) = a e^{bz} + c e^{dz}$$

- 최종 선형 복원:

$$J_c = D_c \cdot \min\left(e^{\beta_c^D(z)\cdot \min(z, z_{\text{clip}})}, \text{max\_gain}\right)$$

- `strength` ($0.0 \sim 1.0$) 블렌딩 및 근거리 감쇠 완화로 인공광(스트로브/비디오 라이트) 환경에도 대응한다.

### Stage 5. 후처리 (Photo Finish)
- 화이트 밸런스(Gray World / Percentile Stretching), 하이라이트 롤오프, 원거리 Red 채널 크로마 디노이징(Chroma Denoising), 선형 → sRGB / Rec.709 감마 인코딩.

---

## 3. 프로그램 아키텍처 및 함수 설계

```text
C:\ai_temp\Aqua\
├── DESIGN.md                        # 본 설계 문서
├── pyproject.toml                   # Python 의존성 및 CLI 설정
├── scripts/
│   └── inspect_orf.py               # .ORF 선형 RGB 잔존 신호·히스토그램 검사 스크립트
├── seathru_studio/
│   ├── __init__.py
│   ├── config.py                    # SeaThruConfig 데이터클래스 (하이퍼파라미터 일괄 관리)
│   ├── main.py                      # CLI 진입점 (inspect / image / video)
│   ├── io_layer/
│   │   ├── image_io.py              # RAW(rawpy) 및 JPG/PNG 선형 로드 / sRGB 저장
│   │   └── video_io.py              # FFmpeg 파이프 기반 디코딩·인코딩 (오디오/메타데이터 보존)
│   ├── depth_engine/
│   │   ├── base_depth.py            # DepthEstimator 추상 인터페이스
│   │   ├── monocular_depth.py       # Depth Anything V2 (Transformers/GPU) 래퍼
│   │   └── depth_calibrator.py      # Disparity -> 유사 미터 거리(z) 매핑 및 스무딩
│   ├── core_seathru/
│   │   ├── backscatter.py           # sample_dark_pixels, fit_backscatter, remove_backscatter
│   │   ├── illuminant.py            # estimate_illuminant (PyTorch GPU / NumPy + 1/4 res Guided Upsample)
│   │   ├── attenuation.py           # fit_attenuation, recover_scene
│   │   ├── postprocess.py           # photo_finish (WB, Chroma Denoise, Gamma)
│   │   └── pipeline.py              # 단일 프레임 Sea-Thru 통합 파이프라인
│   └── video_pipeline/
│       ├── temporal_filter.py       # 프레임 간 파라미터 EMA 평활화 (Scene Cut 감지 포함)
│       └── keyframe_scheduler.py    # N프레임마다 피팅 및 중간 프레임 파라미터 보간
└── outputs/                         # 테스트 결과 및 히스토그램 출력 디렉터리
```

### 핵심 함수 입출력 명세

| 모듈 | 함수명 | 입력 → 출력 | 핵심 역할 |
|---|---|---|---|
| `io_layer` | `load_linear_image(path)` | `str → float32[H,W,3]` | RAW는 `rawpy` 선형 디모자이킹, 일반 이미지는 역감마 적용 후 `[0, 1]` 정규화 |
| `depth_engine` | `estimate_range_map(img, z_min, z_max)` | `img → float32[H,W]` | 단안 깊이 추론 후 물리적 거리 범위 $[z_{\min}, z_{\max}]$ 매핑 |
| `backscatter` | `sample_dark_pixels(img, depth, n_bins, pct)` | `img, depth → dict` | 거리 구간별 하위 1% 어두운 픽셀 좌표·강도 추출 |
| `backscatter` | `fit_backscatter(dark_pts)` | `dict → BackscatterParams` | 채널별 $(B_c^\infty, \beta_c^B, J_c', \beta_c^{D'})$ 멀티스타트 비선형 피팅 |
| `backscatter` | `remove_backscatter(img, depth, params)` | `img, depth, params → D_c` | $D_c = \max(I_c - \hat{B}_c(z), \delta)$ |
| `illuminant` | `estimate_illuminant(D_c, depth, p, eps, iters)` | `D_c, depth → E_c` | 4-연결 깊이 임계값 마스크 반복 평균 (GPU 벡터화 + Guided Upsampling) |
| `attenuation` | `fit_attenuation(E_c, depth)` | `E_c, depth → AttenParams` | $\hat{\beta}_c^D(z)$ 산출 후 2항 지수 함수 $(a, b, c, d)$ 피팅 |
| `attenuation` | `recover_scene(D_c, depth, atten_params, max_gain)` | `D_c, depth, params → J_c` | `max_gain`, `z_clip`, `strength` 적용 장면 복원 |
| `video_pipeline` | `smooth_params(prev, curr, alpha)` | `Params → Params` | 프레임 간 광학 파라미터 EMA 평활화로 색 떨림 방지 |
| `postprocess` | `photo_finish(J_c, wb_mode, gamma)` | `J_c → uint8[H,W,3]` | 채널 밸런싱, 크로마 디노이징, 하이라이트 롤오프, sRGB 감마 인코딩 |

---

## 4. 기준 테스트 샘플 (`P5152803.ORF` / `P5152803.JPG`)

- **장점**: 순수 자연광(Ambient Light), 근경(~1.5m) → 원경(~8~10m) 연속 거리 분포, 거리별 어두운 픽셀 풍부.
- **주의점**: 전체적으로 깊은 청록색이며 Red 채널 감쇠가 심함 → 반드시 `.ORF` 12~14bit 선형 데이터 입력 + `max_gain` 상한 + 크로마 디노이징 필요.

### Red 채널 잔존 신호 판별 기준 (`scripts/inspect_orf.py`)
- **양호**: `Red Mean >= 0.015`, `Near-0(<0.005) < 20%`, 히스토그램이 0에 완전히 붙지 않음.
- **주의**: `Red Mean` 0.005 ~ 0.015 또는 `Near-0` 30~60% → 원거리 `max_gain` 제한 및 크로마 디노이징 필수.
- **한계**: `Red P99 < 0.01`이고 대부분 0에 붙음 → Sea-Thru 단독보다 화이트밸런스 + `strength` 조절 병행 필요.

---

## 5. 단계별 개발 로드맵

### Phase 1 — Python 프로토타입 & 단일 RAW 검증 (현재 단계)
1. `P5152803.ORF` 선형 RGB 디코딩 및 채널별 잔존 신호·히스토그램 확인 (`scripts/inspect_orf.py`)
2. Depth Anything V2 깊이 맵 생성 및 거리 캘리브레이션 확인
3. `P5152803.ORF` 대상 Sea-Thru 5단계 전체 실행 및 중간 산출물(Depth, Backscatter, Illuminant, Recovered, Photo Finish) 시각화 비교
4. 파라미터(`z_min/z_max`, `n_bins`, `max_gain`, `strength`, 크로마 디노이징 강도) 튜닝

### Phase 2 — 영상 파이프라인 확장
1. FFmpeg 파이프 기반 디코딩/인코딩 및 오디오·메타데이터 보존
2. 키프레임 스케줄러(10~15프레임 간격 피팅 + 선형 보간) 및 EMA 시간축 안정화
3. 장면 전환(Scene Cut) 감지 및 시간 일관성 깊이 모델(Video Depth Anything / Optical Flow 스무딩) 연동

### Phase 3 — Rust 데스크톱 앱 이식 (향후)
- `rawpy` → `rawler`
- `PyTorch (Depth Anything V2)` → `ort` (ONNX Runtime + DirectML / CUDA)
- `scipy.optimize.curve_fit` → `levenberg-marquardt` / `argmin` (시그모이드 변수 치환으로 bounds 처리)
- `PyTorch GPU illuminant` → `rayon` / `wgpu` 컴퓨트 셰이더
- `FFmpeg` → `ffmpeg-sidecar` (프로세스 파이핑)
- GUI → `egui (eframe)` 또는 `Tauri`
