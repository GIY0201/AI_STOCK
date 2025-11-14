# AI_STOCK

기술적 지표를 활용한 머신러닝 암호화폐 트레이딩 파이프라인입니다. 이 프로젝트는
Yahoo Finance에서 데이터를 내려받아 다양한 보조지표를 생성하고, 머신러닝 모델로
향후 수익 방향을 예측하여 매수/매도 시그널을 산출합니다.

## 구성 요소

- `ai_stock/data/fetcher.py`: Yahoo Finance에서 OHLCV 데이터를 다운로드합니다.
- `ai_stock/features/indicators.py`: 이동평균, RSI, MACD, 볼린저 밴드 등 다수의 보조지표를 계산합니다.
- `ai_stock/features/feature_engineer.py`: 지표와 가격/수익률 랙을 결합해 학습용 특성 행렬과 레이블을 만듭니다.
- `ai_stock/models/trainer.py`: 시간 순 교차검증과 함께 `HistGradientBoostingClassifier`로 모델을 학습하고 저장/불러오기를 제공합니다.
- `ai_stock/strategy/signal.py`: 예측 확률을 이용해 매수/매도 시그널을 생성하고 간단한 백테스트 지표를 계산합니다.
- `main.py`: 데이터 다운로드부터 모델 학습, 백테스트, 추론까지 커맨드라인 인터페이스를 제공합니다.

## 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 사용법

### 학습 및 백테스트

```bash
python main.py train BTC-USD --start 2020-01-01 --end 2024-01-01 --interval 1d --horizon 1
```

학습이 끝나면 `models/latest_model.joblib` 파일이 생성되며, 교차 검증 결과와 간단한
백테스트 요약이 출력됩니다.

### 추론 및 시그널 생성

```bash
python main.py infer models/latest_model.joblib data.csv
```

`data.csv`는 인덱스에 날짜가 포함된 OHLCV 데이터여야 하며, 최근 20개 레코드의
예측 확률과 매매 시그널이 출력됩니다.

## 참고 사항

- `yfinance` API의 특성상 너무 짧은 기간이나 잘못된 심볼을 입력하면 데이터가
  비어 있을 수 있습니다.
- 프로젝트는 예시용으로 제공되며, 실제 투자 의사결정에 앞서 충분한 검증과 리스크
  관리를 진행해야 합니다.
