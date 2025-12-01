import pandas as pd
from prophet import Prophet
import joblib
import warnings
import os # (!!!) os 모듈 임포트
import tempfile # (!!!) tempfile 모듈 임포트

warnings.filterwarnings('ignore')

# --- 1. 데이터 로드 및 Prophet 형식으로 변환 ---
print("--- 1. master_data.csv 로드 ---")
df = pd.read_csv('master_data.csv')

TARGET_COLUMN = '철근및봉강' # (!!!) 예측할 자재 선택

# (float -> string -> datetime)
df['날짜'] = df['날짜'].astype(str)
df['날짜'] = pd.to_datetime(df['날짜'], format='%Y.%m')

# Prophet은 컬럼 이름을 'ds'(날짜)와 'y'(값)로 정확히 맞춰야 함
df_prophet = df[['날짜', TARGET_COLUMN]].rename(columns={
    '날짜': 'ds',
    TARGET_COLUMN: 'y'
})

print(f"--- 2. '{TARGET_COLUMN}' 예측을 위한 Prophet 모델 훈련 ---")

# (!!!) 수정: 임시 파일을 생성할 폴더 지정
# 프로젝트 폴더 내에 'prophet_temp' 라는 폴더를 사용
temp_dir = os.path.join(os.getcwd(), 'prophet_temp') 
# getcwd()는 현재 작업 폴더 (C:\Capstone2) 경로를 가져옴
os.makedirs(temp_dir, exist_ok=True) # 폴더가 없으면 생성

try:
    # Prophet 모델 생성
    model = Prophet(daily_seasonality=False)

    # (!!!) 수정: fit 할 때 임시 파일 저장 경로(temp_dir)를 지정
    # Prophet은 내부적으로 cmdstanpy를 사용하고, 이는 임시 디렉토리를 사용합니다.
    # cmdstanpy가 사용할 임시 디렉토리를 한글 없는 경로로 직접 지정해줍니다.
    # 참고: Prophet 자체에 직접 경로 지정 옵션은 없어서, cmdstanpy가 쓰는 환경 변수를 임시 변경합니다.
    original_temp = tempfile.tempdir # 원래 임시 폴더 경로 저장
    tempfile.tempdir = temp_dir # 임시 폴더 경로를 우리 폴더로 변경

    model.fit(df_prophet) # 이제 임시 파일은 C:\Capstone2\prophet_temp 에 생성됨

    print("모델 훈련 완료.")

    # --- 3. 훈련된 모델 파일로 저장 ---
    model_filename = f"{TARGET_COLUMN}_prophet_model.pkl"
    joblib.dump(model, model_filename)

    print(f"\n[성공] Prophet 모델이 '{model_filename}'으로 저장되었습니다.")

    # --- 4. (참고) 훈련 데이터 예측 결과 시각화 ---
    try:
        future = model.make_future_dataframe(periods=0)
        forecast = model.predict(future)
        
        fig = model.plot(forecast)
        fig.savefig('prediction_prophet_train_fit.png')
        print("[성공] 훈련 데이터 적합(Fit) 그래프가 'prediction_prophet_train_fit.png'로 저장되었습니다.")
    except Exception as e:
        print(f"[그래프 저장 오류] {e}")

except Exception as e:
    print(f"[Prophet 훈련 오류] {e}")
    print("  > 임시 폴더 관련 문제가 계속 발생하면 Prophet 대신 다른 시계열 모델(예: ARIMA)을 고려해야 할 수 있습니다.")
finally:
    # (!!!) 수정: 임시 폴더 설정을 원래대로 되돌림 (중요!)
    if 'original_temp' in locals():
        tempfile.tempdir = original_temp