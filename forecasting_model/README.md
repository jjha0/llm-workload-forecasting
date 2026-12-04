# BurstGPT Workload Forecasting

「LLM 추론 요청량 예측과 GPU 용량 계획」 프로젝트의 예측 모델 구현 및 학습·평가 코드이다.

BurstGPT의 5분 단위 API/Conversation 로그를 기반으로 향후 1시간(12 steps)의 요청 수, 입력 토큰 수, 출력 토큰 수를 예측한다.

## Models

- Naive
- Seasonal Naive
- LSTM
- N-BEATS

API 로그와 대화 로그에는 모델별로 동일한 하이퍼파라미터를 적용하되, 가중치는 별도로 학습한다.

## File Structure

```text
forecasting_model/
├── data/
│   ├── burstgpt_ts_5min.csv
│   └── burstgpt2_ts_5min.csv
├── config.py
├── data.py
├── models.py
├── metrics.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
└── .gitignore
```

| 파일 | 설명 |
|---|---|
| `config.py` | 최종 모델 및 공통 실험 설정 |
| `data.py` | 데이터 전처리 및 슬라이딩 윈도우 생성 |
| `models.py` | LSTM 및 N-BEATS 모델 구현 |
| `metrics.py` | WAPE 및 MASE 계산 |
| `train.py` | 모델 학습 및 체크포인트 저장 |
| `evaluate.py` | Naive 및 Seasonal Naive 구현, 네 모델의 예측 및 성능 평가 |
| `requirements.txt` | 실행 환경 및 의존성 |

## Dataset

원본 BurstGPT 데이터를 5분 단위로 집계하고 시간순으로 분할한 데이터를 사용한다.

| 파일 | 용도 |
|---|---|
| `burstgpt_ts_5min.csv` | 모델 학습, 검증 및 평가 |
| `burstgpt2_ts_5min.csv` | 이후 기간의 일반화 평가 |

파일 1은 Train 70%, Validation 15%, Test 15%로 분할한다. 정규화 기준은 파일 1의 Train에서만 계산하며, 파일 2는 재학습 없이 평가한다.

- Source: [BurstGPT](https://github.com/HPMLL/BurstGPT)
- Reference: Wang et al. (2025), [BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems](https://doi.org/10.1145/3711896.3737413)
- Data License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Modifications: 5-minute aggregation, feature extraction, chronological data splitting

## Model Configuration

| 항목 | LSTM | N-BEATS |
|---|---|---|
| Lookback | 72 (6시간) | 12 (1시간) |
| Hidden Size | 32 | 64 |
| Architecture | 2 LSTM layers | 3 blocks, 4 FC layers per block |
| Dropout | 0.1 | 0.1 |
| Data Transformation | StandardScaler | Log1p + StandardScaler |
| Parameters | 14,372 | 56,244 |

**Common Settings**

| 항목 | 설정 |
|---|---|
| Seed | 42 |
| Horizon | 12 |
| Batch Size | 128 |
| Loss Function | MAE |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Max Epochs | 60 |
| Early Stopping Patience | 10 |
| Gradient Clipping | 1.0 |
| LR Scheduler | ReduceLROnPlateau |

모든 모델의 평가 대상 시점을 동일하게 유지하며, 검증 평균 WAPE가 가장 낮은 체크포인트를 사용한다.

## Usage

`forecasting_model/` 폴더에서 다음 명령을 실행한다.

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Training

```bash
python train.py
```

LSTM과 N-BEATS를 API 및 대화 로그별로 학습한다. 학습된 가중치는 `checkpoints/`에 저장된다.

특정 모델과 로그만 학습할 수도 있다.

```bash
python train.py --model lstm --group api
python train.py --model nbeats --group conv
```

GPU가 사용 가능한 경우 CUDA를 사용하며, CPU로 실행하려면 `--device cpu`를 지정한다.

### 3. Evaluation

```bash
python evaluate.py
```

네 모델의 예측 성능을 다음 구간에서 평가한다.

- File 1: Validation / Test
- File 2: All / Test

평가 지표는 WAPE, MASE, Step별 Naive 대비 WAPE 개선율, 요청 수 과소예측률이다.

## Output

학습 및 평가 결과는 실행 시 자동으로 생성된다.

```text
checkpoints/
results/
├── training/
└── evaluation/
    ├── main/
    └── additional_results/
```

평가 지표와 실제값·예측값은 CSV 형식으로 저장된다. 학습된 가중치와 기존 실험 결과는 저장소에 포함하지 않는다.

## Reproducibility

본 코드는 최종 설정의 예측 모델 학습 및 평가를 위해 정리되었다. 하이퍼파라미터 탐색, Seed별 후보 비교, 합본 학습, 시각화 및 GPU 비용 산정은 포함하지 않는다.

Python 3.13.5 및 PyTorch 2.10.0 CPU 환경에서 기존 데이터와 최종 체크포인트를 사용한 평가 결과가 기존 실험과 일치함을 확인했다.

두 딥러닝 모델의 1 epoch 학습을 검증했으나, 전체 재학습에 따른 결과의 일치 여부는 검증하지 않았다. N-BEATS 학습 코드는 기존 공통 실험 방식을 기준으로 구성했으며, 실행 환경에 따라 미세한 수치 차이가 발생할 수 있다.