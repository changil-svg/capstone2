import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import joblib
import warnings

warnings.filterwarnings('ignore')

# --- 1. 데이터 로드 및 ARIMA 형식으로 변환 ---
print("--- 1. master_data.csv 로드 ---")
df = pd.read_csv('master_data.csv')

TARGET_COLUMN = '철근및봉강' 

# '날짜'를 인덱스로 설정 (ARIMA 필수 요구사항)
df['날짜'] = df['날짜'].astype(str)
df['날짜'] = pd.to_datetime(df['날짜'], format='%Y.%m', errors='coerce')
df = df.dropna(subset=['날짜']) 

# ARIMA는 예측 대상(Y)만 필요하며, 외부 변수(X)는 옵션입니다.
# Prophet과 달리 ARIMA는 Y값 자체의 패턴에 집중합니다.
df_arima = df[['날짜', TARGET_COLUMN]].set_index('날짜')

print(f"--- 2. '{TARGET_COLUMN}' 예측을 위한 ARIMA 모델 훈련 ---")

# ARIMA 모델 파라미터 (p, d, q) 정의: (2, 1, 1)이 시계열에서 일반적
# p (자기회귀 차수) = 2, d (차분 차수) = 1, q (이동평균 차수) = 1
order_tuple = (2, 1, 1)

try:
    # 3. 모델 훈련
    model = ARIMA(df_arima, order=order_tuple)
    model_fit = model.fit()

    print("ARIMA 모델 훈련 완료.")

    # --- 4. 훈련된 모델 파일로 저장 ---
    model_filename = f"{TARGET_COLUMN}_arima_model.pkl"
    joblib.dump(model_fit, model_filename)

    print(f"\n[성공] ARIMA 모델이 '{model_filename}'으로 저장되었습니다.")

except Exception as e:
    print(f"[ARIMA 훈련 오류] {e}")
    print("  > 데이터가 부족하거나, 파라미터(order=(p,d,q))가 적합하지 않을 수 있습니다.")


# --- 5. (참고) 훈련 데이터 예측 결과 시각화 ---
try:
    # 훈련 기간의 예측값 생성
    forecast = model_fit.predict(start=df_arima.index[0], end=df_arima.index[-1], dynamic=False)
    
    # 예측 결과를 그래프로 저장
    plt.figure(figsize=(10, 6))
    plt.plot(df_arima.index, df_arima[TARGET_COLUMN], label='실제 가격', color='blue')
    plt.plot(df_arima.index, forecast, label='ARIMA 예측 적합', color='red', linestyle='--')
    plt.title(f"ARIMA({order_tuple}) 모델 훈련 결과")
    plt.xlabel('날짜')
    plt.ylabel('가격 지수')
    plt.legend()
    plt.savefig('prediction_arima_train_fit.png')
    print("[성공] 훈련 데이터 적합 그래프가 'prediction_arima_train_fit.png'로 저장되었습니다.")
except Exception as e:
    print(f"[그래프 저장 오류] {e}")