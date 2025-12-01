import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import joblib
import warnings
import matplotlib.pyplot as plt

# 경고 메시지 및 한글 설정
warnings.filterwarnings('ignore')
plt.rc('font', family='Malgun Gothic') 

# 예측 대상 자재 목록
TARGET_COLUMNS = ['철근및봉강', '시멘트', '레미콘'] 

# --- 1. 데이터 로드 및 ARIMA 형식으로 변환 ---
print("--- 1. master_data.csv 로드 ---")
try:
    # index_col=False로 읽고, '날짜' 컬럼을 명시적으로 사용
    df = pd.read_csv('master_data.csv', index_col=False) 
    
    # '날짜' 컬럼 존재 확인
    if '날짜' not in df.columns:
        if 'Unnamed: 0' in df.columns and len(df.columns) > 1:
            date_col_name = df.columns[1] # 두 번째 컬럼을 날짜로 간주
            df = df.rename(columns={date_col_name: '날짜'})
            print(f"  > '날짜' 컬럼을 찾지 못해 두 번째 컬럼('{date_col_name}')을 사용합니다.")
        else:
            raise ValueError("'날짜' 컬럼을 찾을 수 없습니다.")
            
    # (!!!) 수정: 날짜 형식을 '%Y-%m-%d'로 변경
    df['날짜'] = df['날짜'].astype(str)
    df['날짜'] = pd.to_datetime(df['날짜'], format='%Y-%m-%d', errors='coerce') 
    
    # 최종 정제: 결측치 및 중복 날짜 제거
    df = df.dropna(subset=['날짜']).drop_duplicates(subset=['날짜'], keep='last')
    
    # 행 수 확인 (10개 미만이면 치명적 오류)
    if len(df) < 10:
        print(f"[치명적 오류] 데이터 로드 후 행이 {len(df)}개 밖에 남지 않았습니다. master_data.csv 내용을 확인하세요.")
        exit()

    df = df.set_index('날짜')

except Exception as e:
    print(f"[치명적 오류] master_data.csv 로드 실패: {e}")
    exit()

# ARIMA 파라미터 정의 (최종 안정화 버전)
order_tuple = (1, 1, 1) 

for TARGET_COLUMN in TARGET_COLUMNS:
    print(f"\n--- 2. '{TARGET_COLUMN}' 예측 모델 훈련 시작 (ARIMA{order_tuple}) ---")
    
    df_arima = df[[TARGET_COLUMN]]
    
    try:
        # 모델 훈련
        model = ARIMA(df_arima, order=order_tuple)
        model_fit = model.fit()

        print(f"  > {TARGET_COLUMN} ARIMA 모델 훈련 완료.")

        # --- 3. 훈련된 모델 파일로 저장 ---
        model_filename = f"{TARGET_COLUMN}_arima_model.pkl"
        joblib.dump(model_fit, model_filename)
        print(f"  > [성공] 모델이 '{model_filename}'으로 저장되었습니다.")

        # --- 4. 훈련 데이터 적합 그래프 저장 ---
        start_date = df_arima.index[0]
        end_date = df_arima.index[-1]
        
        forecast = model_fit.predict(start=start_date, end=end_date, dynamic=False)
        
        df_plot = df_arima.copy()
        df_plot['Forecast'] = forecast
        
        plt.figure(figsize=(10, 6))
        plt.plot(df_plot.index, df_plot[TARGET_COLUMN], label='실제 가격', color='blue')
        plt.plot(df_plot.index, df_plot['Forecast'], label='ARIMA 예측 적합', color='red', linestyle='--')
        plt.title(f"{TARGET_COLUMN} ARIMA({order_tuple}) 모델 훈련 결과")
        plt.xlabel('날짜')
        plt.ylabel('가격 지수')
        plt.legend()
        plt.savefig(f'prediction_{TARGET_COLUMN}_fit.png')
        plt.close() 
        print(f"  > [성공] 적합 그래프가 저장되었습니다.")
        
    except Exception as e:
        print(f"  > [치명적 오류] {TARGET_COLUMN} 훈련 실패 및 파일 저장에 실패했을 수 있습니다. 오류: {e}")

print("\n--- 모든 모델 훈련 프로세스 완료 ---")