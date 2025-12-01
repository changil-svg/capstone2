import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression # (!!!) RandomForest -> LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import joblib 
import warnings
import numpy as np

warnings.filterwarnings('ignore')

# --- 0. 폰트 설정 ---
try:
    font_path = "c:/Windows/Fonts/malgun.ttf"
    font_name = fm.FontProperties(fname=font_path).get_name()
    plt.rc('font', family=font_name)
except FileNotFoundError:
    print("[경고] '맑은 고딕' 폰트를 찾을 수 없습니다.")

# --- 1. 데이터 로드 및 시차 특성 생성 ---
print("--- 1. master_data.csv 로드 ---")
df = pd.read_csv('master_data.csv') 

TARGET_COLUMN = '철근및봉강' 
X_COLUMNS = ['유가', '환율', '금리'] 

df['날짜'] = df['날짜'].astype(str)
df['날짜'] = pd.to_datetime(df['날짜'], format='%Y.%m')
df = df.sort_values(by='날짜').reset_index(drop=True)

print("--- 2. 시차(Lag) 특성 생성 (Y값 포함) ---")
lag_months = [1, 3, 6] 
df_lagged = df.copy()

# (!!!) LinearRegression은 '지난달 가격'을 포함해야 함
for col in [TARGET_COLUMN] + X_COLUMNS:
    if col not in df_lagged.columns:
        print(f"[오류] '{col}' 컬럼이 master_data.csv에 없습니다.")
        exit()
    for lag in lag_months:
        lag_col_name = f'{col}_lag{lag}m'
        df_lagged[lag_col_name] = df_lagged[col].shift(lag)

df_lagged = df_lagged.dropna()

if df_lagged.empty:
    print("[오류] 시차 특성 생성 후 데이터가 모두 사라졌습니다.")
    exit()

# --- 2. AI 모델 훈련 ---
print("--- 3. 훈련용 / 테스트용 데이터 분리 ---")

Y = df_lagged[TARGET_COLUMN] 
y_columns = ['시멘트', '레미콘', '철근및봉강']
x_drop_cols = ['날짜'] + y_columns 
X = df_lagged.drop(columns=x_drop_cols) 

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, shuffle=False)

if X_train.empty or y_train.empty:
    print("[오류] 훈련 데이터가 비어있습니다.")
    exit()

print(f"  > 훈련 데이터: {len(X_train)}개 / 테스트 데이터: {len(X_test)}개")

# (!!!) 모델을 'LinearRegression'으로 변경
print("--- 4. LinearRegression 모델 훈련 시작 ---")
model = LinearRegression(n_jobs=-1)
model.fit(X_train, y_train)
print("모델 훈련 완료.")

# --- 3. 모델 평가 ---
print("--- 5. 모델 성능 평가 (R2 Score) ---")
y_train_pred = model.predict(X_train)
train_r2 = r2_score(y_train, y_train_pred)
print(f"  > 훈련 R2 점수: {train_r2:.4f}")

y_test_pred = model.predict(X_test)
test_r2 = r2_score(y_test, y_test_pred)
print(f"  > 테스트 R2 점수: {test_r2:.4f} (낮은 값(e.g., 0.03)이 정상)")

# --- 4. 모델 분석 결과 저장 (!!! 핵심 보완 사항 !!!) ---
print("\n--- 7. 모델 영향력 분석 및 저장 ---")
# 영향력의 '크기' (절대값)를 기준으로 정렬
coefs = pd.Series(np.abs(model.coef_), index=X.columns).sort_values(ascending=False)
print(coefs.head(5))

# (!!!) 분석 결과를 'coef.pkl' 파일로 저장
joblib.dump(coefs, 'model_coef.pkl')
print("[성공] 모델 영향력(계수)을 'model_coef.pkl'로 저장했습니다.")


# --- 5. 결과 시각화 ---
print("--- 6. 결과 그래프 생성 (prediction_vs_actual_linear.png) ---")
plt.figure(figsize=(15, 7))
dates_all = df_lagged['날짜']
dates_test = dates_all.iloc[len(X_train):]

plt.plot(dates_all, Y, label='실제 가격 (전체)', color='gray', linestyle='--')
plt.plot(dates_test, y_test, label='실제 가격 (Test)', color='blue', linewidth=2)
plt.plot(dates_test, y_test_pred, label='AI 예측 가격 (Test)', color='red', linestyle='-', linewidth=2)

plt.title(f"[{TARGET_COLUMN}] LinearRegression 예측 결과 (Test R2: {test_r2:.4f})")
plt.xlabel("날짜")
plt.ylabel("가격 지수")
plt.legend()
plt.grid(True)
plt.savefig('prediction_vs_actual_linear.png') # (!!!) 그래프 이름 변경
print("[성공] 예측 결과 그래프가 'prediction_vs_actual_linear.png'로 저장되었습니다.")