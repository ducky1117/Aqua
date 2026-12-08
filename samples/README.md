# Test Samples (`samples/`)

`Aqua — Sea-Thru Studio`와 `aqua-rs` CLI의 사진·영상 복원 기능을 바로 테스트할 수 있도록 제공하는 공개용 수중 샘플입니다.

## 포함된 파일 (총 약 5.4 MB)

| 파일 | 해상도 / 길이 | 크기 | 장면 특징 (테스트 포인트) |
|---|---:|---:|---|
| `reef_feather_star.jpg` | 2000×1500 | 0.93 MB | 깊은 청록 암반 + 바다나리 (강한 산란광·적색 감쇠 복원) |
| `grouper_bluewater.jpg` | 2000×1500 | 0.81 MB | 강한 청색 감쇠 + 바닥 모래/어류 (근경→원경 거리별 복원) |
| `coral_garden_green.jpg` | 2000×1500 | 1.20 MB | 강한 녹색 수중 색편향 + 산호 군락 (녹색 수질 화이트밸런스) |
| `thresher_shark_sample.mp4` | 1280×720 · 6초 (164f) | 2.43 MB | 환도상어 + 바닥 산호 (H.264 BT.709, 무음, 시간 안정화 테스트) |

## 개인정보 제거 조치 (Sanitization)
- **시각 검수:** 다이버·인물·장비 식별 정보가 없는 순수 해양 생물·산호 장면만 선별했습니다.
- **이미지 메타데이터 완전 제거:** 원본 픽셀 버퍼에서만 새로 인코딩해 EXIF, GPS 위치, 촬영 일시, XMP, 카메라 시리얼·MakerNotes가 **0 바이트**임을 검증했습니다.
- **영상 메타데이터 및 오디오 완전 제거:** `-map 0:v:0 -an -sn -dn -map_metadata -1 -fflags +bitexact`로 오디오 트랙, GPS/GPMF 텔레메트리, 촬영 일시·위치 태그를 모두 제거하고 BT.709 색공간 태그만 유지했습니다.

## 빠른 테스트

### 데스크톱 앱 (`aqua-studio.exe`)
- **사진 보정 탭:** `폴더 열기` → `samples` 폴더 선택
- **영상 복원 탭:** `영상 선택` → `samples/thresher_shark_sample.mp4` 선택 후 복원 실행

### CLI (`aqua-rs.exe`)
```powershell
# 사진 복원 테스트
rust_aqua\target\release\aqua-rs.exe image samples\reef_feather_star.jpg -o outputs\reef_restored.jpg `
  --model models\depth_anything_v2_small.onnx --provider directml

# 영상 복원 테스트
rust_aqua\target\release\aqua-rs.exe video samples\thresher_shark_sample.mp4 -o outputs\shark_restored.mp4 `
  --model models\depth_anything_v2_small.onnx --provider directml
```
