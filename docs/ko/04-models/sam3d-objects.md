# SAM 3D Objects

SAM 3D Objects(Meta)는 사진 한 장과 물체 마스크로 3D 물체를 만듭니다. 결과는 돌려 볼 수 있는 3D 가우시안 묶음입니다.
먼저 MoGe가 사진의 포인트맵을 추정합니다. 이어서 지오메트리 플로가 물체의 복셀과 자세를 만들고, 텍스처 플로가 그 복셀 위의 잠재 표현을 만듭니다.
마지막으로 디코더가 이 잠재 표현을 가우시안(표준 3DGS PLY)으로 바꿉니다.

구현은 실험 단계입니다 (`models/experimental/sam3d_objects/`, MoGe는 `models/experimental/moge/`).

**참고**: [논문과 코드](https://github.com/facebookresearch/sam-3d-objects),
[체크포인트](https://huggingface.co/facebook/sam-3d-objects). 가중치와 공식 코드는 SAM License를 따릅니다.

## 실행

두 프로그램을 차례로 실행합니다.

```bash
sam3d-preprocess-run --image photo.png --out pre/ --moge-ckpt data/ckpts/moge-vitl --fp16
sam3d-objects-run --input pre/ --out out/ --ckpt data/ckpts/sam3d-objects \
    --ss-steps 4 --ss-shortcut --slat-steps 12 [--fast texture]
```

- 마스크는 `photo.png`의 알파 채널에 넣거나 `--mask FILE`로 줍니다.
- 결과 물체는 `out/object.ply`입니다. `out/result.json`에는 복셀 수, 가우시안 수, 자세, 단계별 시간이 들어 있습니다.
- 앱은 진행 줄(`[vai3d] shape i/N`, `[vai3d] texture i/N`)을 읽어 진행률을 표시합니다.
- 기본은 FP16입니다. `--fp32`는 데스크톱에서 검증할 때만 씁니다.

공식 파이프라인은 플로마다 25단계를 돌립니다. 앱은 체크포인트에 들어 있는 증류 지오메트리 모드(`--ss-shortcut`, 4단계, CFG 없음)와 텍스처 12단계를 씁니다.

## 빠른 모드

`--fast texture`를 켜면 텍스처 단계 일부가 네트워크를 다시 돌리지 않고 앞 단계의 출력을 재사용합니다.
Fast-SAM3D([arXiv 2602.05293](https://arxiv.org/abs/2602.05293))의 수식을 보고 새로 구현했으며, 코드는 가져오지 않았습니다.

- **건너뛴 단계**: 마지막으로 계산한 두 출력을 잇는 직선 위의 값을 씁니다 (논문의 1차 테일러 단계).
- **건너뛸 단계를 고르는 방법**: 마지막 두 출력의 상대 변화량에 단계 크기를 곱해, 마지막으로 계산한 단계 이후로 더해 갑니다.
  이 합이 `--fast-threshold`(0.5)에 닿거나, 연속으로 `--fast-max-skips`(1)번 건너뛰면 그 단계는 네트워크를 돌립니다.
- **항상 계산하는 단계**: 처음 두 단계, 마지막 단계, CFG가 켜지거나 꺼지는 첫 단계.

`--fast`를 주지 않으면 플로는 그대로입니다. 이 기능을 넣기 전과 PLY가 바이트 단위로 같습니다.

앱 설정, FP16으로 잰 결과입니다. PSNR은 빠른 모드 결과와 전체 단계 결과를 8방향에서 렌더링해 비교한 값입니다.

| | 텍스처 단계 실행 | 텍스처 | 전체 | PSNR |
|---|---:|---:|---:|---:|
| Mac (M3 Pro), 강아지 | 12 → 7 | 29.6 → 17.6초 | 54.2 → 42.5초 | 46.1 dB |
| Mac (M3 Pro), 사람 | 12 → 7 | 18.6 → 11.3초 | 42.7 → 35.0초 | 45.4 dB |
| 폰 (삼성, Xclipse GPU), 강아지 | 12 → 7 | 111.8 → 76.7초 | | |
| 폰 (삼성, Xclipse GPU), 사람 | 12 → 7 | 88.4 → 55.3초 | | |

폰은 온도에 따라 전체 시간이 달라지므로 텍스처 단계만 비교했습니다.

`--fast shape`도 있지만, 4단계 증류 모드에서는 안전하게 건너뛸 단계가 없습니다.
억지로 한 단계를 건너뛰면 복셀이 바뀌고(강아지 11,649 → 12,501개), 렌더링 PSNR이 약 28 dB로 떨어집니다.

## 검증

`models/experimental/sam3d_objects/conformance.py`는 공식 파이프라인의 단계별 덤프와 포트를 비교합니다.
물체 네 개에 대해 지오메트리와 텍스처 단계를 FP16과 FP32로 확인하고, 반드시 실패해야 하는 변형도 함께 돌립니다.
빠른 모드는 여기에 포함되지 않습니다. 기준 데이터가 공식 25단계 플로이기 때문입니다.
