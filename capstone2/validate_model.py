import pandas as pd
import numpy as np
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
import warnings
import os

warnings.filterwarnings('ignore')

# 설정
TARGET_COLUMNS = ['철근및봉강', '시멘트', '레미콘']
LAGS = [1, 2, 3, 4, 5, 6] 

print("--- 🚀 AI 모델 성능 검증 (Backtesting) 시작 ---")
print("   > 2025년 8월까지 데이터로 학습하고, 2025년 9월 가격을 예측하여 비교합니다.\n")

# 1. 데이터 로드
try:
    df = pd.read_csv('master_data.csv', index_col=False)
    if '날짜' not in df.columns:
        if 'Unnamed: 0' in df.columns:
            df = df.rename(columns={df.columns[1]: '날짜'})
    
    df['날짜'] = df['날짜'].astype(str)
    df['날짜'] = pd.to_datetime(df['날짜'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['날짜']).drop_duplicates(subset=['날짜'], keep='last').set_index('날짜')
    
    # (핵심) 데이터 분리: 2025년 9월을 정답지로 숨김
    train_df = df.iloc[:-1] # 2016.01 ~ 2025.08 (학습용)
    test_df = df.iloc[-1:]  # 2025.09 (정답 확인용)
    
    target_date = test_df.index[0].strftime('%Y년 %m월')
    print(f"   ✅ 검증 대상: {target_date} 데이터\n")

except Exception as e:
    print(f"[오류] 데이터 로드 실패: {e}")
    exit()

# 2. 자재별 검증 루프
results = []

for col in TARGET_COLUMNS:
    print(f"--- [{col}] 검증 중... ---")
    
    # --- A. ARIMA 검증 ---
    try:
        # 8월까지 데이터로 훈련
        arima_model = ARIMA(train_df[col], order=(1, 1, 1))
        arima_fit = arima_model.fit()
        
        # 9월 예측 (1개월)
        arima_pred = arima_fit.forecast(steps=1).values[0]
    except:
        arima_pred = 0.0
        
    # --- B. XGBoost 검증 ---
    try:
        # 데이터 전처리 (Lag 생성)
        data = df[[col]].copy() # 전체에서 Lag를 만들어야 끊김이 없음
        data['target_diff'] = data[col].diff()
        for lag in LAGS:
            data[f'lag_{lag}'] = data[col].shift(lag)
        
        # 8월 데이터까지만 잘라서 학습 데이터 생성
        train_data = data.loc[train_df.index].dropna()
        
        X_train = train_data.drop(columns=[col, 'target_diff'])
        y_train = train_data['target_diff']
        
        # 8월까지 데이터로 훈련
        xgb_model = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=5)
        xgb_model.fit(X_train, y_train)
        
        # 9월 예측을 위한 입력값 (8월 시점의 데이터)
        last_row = data.loc[train_df.index[-1]] # 8월 행
        # 다음 달(9월) 예측을 위한 Feature 생성 (현재 8월값 -> lag_1, 7월값 -> lag_2...)
        # data에서 이미 shift된 값을 가져오는 게 아니라, 현재 history에서 수동으로 만들어야 정확함
        # 하지만 여기서는 간단히 data에 이미 생성된 9월행의 X값(lag feature)을 가져오는 게 편함
        # 9월 행은 실제 값은 숨겨야 하지만, lag feature(과거값)는 써도 됨.
        X_test = data.loc[test_df.index].drop(columns=[col, 'target_diff'])
        
        pred_diff = xgb_model.predict(X_test)[0]
        
        # 8월 가격 + 예측 변동폭 = 9월 예측 가격
        last_price = train_df[col].iloc[-1]
        xgb_pred = last_price + pred_diff
        
    except Exception as e:
        print(e)
        xgb_pred = 0.0

    # --- 결과 저장 ---
    actual = test_df[col].values[0]
    
    # 오차율 계산
    arima_error = abs(actual - arima_pred) / actual * 100
    xgb_error = abs(actual - xgb_pred) / actual * 100
    
    print(f"   실제값: {actual:.2f}")
    print(f"   ARIMA : {arima_pred:.2f} (오차: {arima_error:.2f}%)")
    print(f"   XGBoost: {xgb_pred:.2f} (오차: {xgb_error:.2f}%)")
    print("--------------------------------")

print("\n✅ 검증 완료! 오차율이 낮을수록 AI가 정확하게 맞춘 것입니다.")