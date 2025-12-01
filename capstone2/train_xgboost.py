import pandas as pd
import xgboost as xgb
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

TARGET_COLUMNS = ['철근및봉강', '시멘트', '레미콘']
LAGS = [1, 2, 3, 4, 5, 6] 

# --- 1. 데이터 로드 ---
print("--- 1. master_data.csv 로드 ---")
try:
    df = pd.read_csv('master_data.csv', index_col=False)
    if '날짜' not in df.columns:
        if 'Unnamed: 0' in df.columns:
            df = df.rename(columns={df.columns[1]: '날짜'})
    
    df['날짜'] = df['날짜'].astype(str)
    df['날짜'] = pd.to_datetime(df['날짜'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['날짜']).drop_duplicates(subset=['날짜'], keep='last').set_index('날짜')
    
    if len(df) > 1:
        df = df.iloc[:-1]

except Exception as e:
    print(f"[오류] 데이터 로드 실패: {e}")
    exit()

# --- 2. 모델 훈련 및 저장 ---
for col in TARGET_COLUMNS:
    print(f"\n--- '{col}' XGBoost 훈련 시작 (변화량 예측) ---")
    
    data = df[[col]].copy()
    
    # (!!!) 핵심 수정: 정답(y)을 '가격'이 아니라 '전달 대비 변화량(Diff)'으로 설정
    data['target_diff'] = data[col].diff() 
    
    # 입력(X)는 여전히 '과거의 가격들'을 사용
    for lag in LAGS:
        data[f'lag_{lag}'] = data[col].shift(lag)
        
    data = data.dropna()
    
    X = data.drop(columns=[col, 'target_diff']) # 현재 가격과 정답 제거
    y = data['target_diff'] # 정답은 '변화량'
    
    model = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=5)
    model.fit(X, y)
    
    print(f"  > {col} 훈련 완료.")
    
    model_filename = f"{col}_xgboost_model.pkl"
    joblib.dump(model, model_filename)
    print(f"  > [성공] 모델 저장: {model_filename}")

print("\n--- 모든 XGBoost 모델 훈련 완료 ---")