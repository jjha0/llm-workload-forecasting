# LLM Inference Workload Forecasting and GPU Capacity Planning

BurstGPT 데이터를 활용한 LLM 추론 요청량 예측 및 GPU 용량 계획 프로젝트이.

## 프로젝트 개요

- API 로그와 대화 로그의 요청 패턴 분석
- Naive, Seasonal Naive, LSTM, N-BEATS를 활용한 시계열 예측
- 예측 결과를 기반으로 한 GPU 용량 및 운영 비용 산정
- 자원 할당 정책별 비용과 과소산정 위험 비교

## 저장소 구성

- `forecasting/`: 예측 모델 구현, 학습 및 성능 평가
- `gpu_capacity/`: GPU 용량 및 비용 산정

## 데이터셋

[BurstGPT](https://github.com/HPMLL/BurstGPT)

## 실행 방법

세부 구현 내용과 실행 방법은 각 폴더의 코드 및 README를 참고해 주세요.
