import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
import warnings
import xgboost as xgb 

warnings.filterwarnings('ignore')

# --- 1. 앱 기본 설정 (아이콘 및 레이아웃) ---
st.set_page_config(
    layout="wide", 
    page_title="건설 자재 AI 예측 솔루션", 
    page_icon="🏗️"
)

# --- 2. 커스텀 CSS (디자인 꾸미기) ---
st.markdown("""
    <style>
    /* 메인 타이틀 스타일 */
    .main-title {
        font-size: 3rem;
        color: #2c3e50;
        font-weight: 700;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #7f8c8d;
        margin-bottom: 20px;
    }
    /* 버튼 스타일 (건설 안전모 색상 느낌) */
    .stButton>button {
        background-color: #f39c12;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #e67e22;
        color: white;
    }
    /* 카드형 컨테이너 스타일 */
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #f39c12;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# --- 타이틀 영역 ---
st.markdown('<p class="main-title">🏗️ 건설 자재 가격 예측 AI 솔루션</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">ARIMA(통계)와 XGBoost(머신러닝) 앙상블을 통한 자재비 리스크 관리 대시보드</p>', unsafe_allow_html=True)
st.markdown("---")

# --- 설정값 ---
TARGET_COLUMNS_LIST = ['철근및봉강', '시멘트', '레미콘']
LAGS = [1, 2, 3, 4, 5, 6] 

# --- 데이터 및 모델 로드 함수 ---
@st.cache_data
def load_data(filepath):
    try:
        # (!!!) 수정: index_col=False 및 날짜 컬럼 명시적 지정
        df = pd.read_csv(filepath, index_col=False)
        if '날짜' not in df.columns:
            if 'Unnamed: 0' in df.columns:
                df = df.rename(columns={df.columns[1]: '날짜'})
        
        df['날짜'] = df['날짜'].astype(str)
        # (!!!) 수정: 날짜 형식을 '%Y-%m-%d'로 변경 (중요!)
        df['날짜'] = pd.to_datetime(df['날짜'], format='%Y-%m-%d', errors='coerce')
        
        # 데이터 정제
        df = df.dropna(subset=['날짜']).drop_duplicates(subset=['날짜'], keep='last').set_index('날짜')
        
        if df.empty: return pd.DataFrame()
        # (!!!) 수정: 마지막 행 제거 로직 삭제 (데이터 손실 방지)
        return df 
    except Exception as e:
        return pd.DataFrame()

@st.cache_resource
def load_arima_model(target):
    try: return joblib.load(f"{target}_arima_model.pkl")
    except: return None

@st.cache_resource
def load_xgboost_model(target):
    try: return joblib.load(f"{target}_xgboost_model.pkl")
    except: return None

def forecast_xgboost(model, history_data, steps):
    future_predictions = []
    current_history = history_data.tolist()
    last_price = current_history[-1]
    for _ in range(steps):
        features = []
        for lag in LAGS:
            features.append(current_history[-lag])
        features_array = np.array([features])
        feature_names = [f'lag_{lag}' for lag in LAGS]
        input_df = pd.DataFrame(features_array, columns=feature_names)
        pred_diff = model.predict(input_df)[0]
        new_price = last_price + pred_diff
        future_predictions.append(new_price)
        current_history.append(new_price)
        last_price = new_price
    return future_predictions

df_master = load_data('master_data.csv')

# --- 3. 사이드바 (설정 메뉴) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2666/2666505.png", width=100)
    st.header("⚙️ 예측 설정")
    
    selected_target = st.selectbox("1. 분석 자재 선택", TARGET_COLUMNS_LIST)
    months_to_predict = st.slider("2. 예측 기간 (개월)", 1, 12, 3)
    
    st.markdown("---")
    st.write("💰 **실물 가격 변환 (옵션)**")
    
    default_price = 0
    price_label = "현재 시장 가격 (원)"
    
    if selected_target == '철근및봉강':
        rebar_prices = {'직접 입력': 0, 'SD400 (D10mm)': 680, 'SD400 (D13~D32mm)': 675, 'SD500 (D10mm)': 720, 'SD600 (D10mm)': 760}
        rebar_type = st.selectbox("규격 선택", list(rebar_prices.keys()))
        default_price = rebar_prices[rebar_type]
        price_label = "kg당 가격 (원)"
    elif selected_target == '시멘트':
        default_price = 112000
        price_label = "1톤당 가격 (원)"
    elif selected_target == '레미콘':
        default_price = 594100
        price_label = "대당 가격 (원)"

    current_price_input = st.number_input(price_label, value=default_price, min_value=0)
    
    st.markdown("---")
    run_btn = st.button("🚀 예측 실행하기")
    st.caption("Designed by Capstone Team 2")

# --- 4. 메인 화면 (탭 구조) ---
if df_master.empty:
    st.error("🚨 데이터 로드 실패. 'master_data.csv' 파일을 확인해주세요.")
else:
    tab1, tab2 = st.tabs(["📈 가격 예측 대시보드", "📊 데이터 상관관계 분석"])

    # === TAB 1: 가격 예측 ===
    with tab1:
        if run_btn:
            arima_model = load_arima_model(selected_target)
            xgb_model = load_xgboost_model(selected_target)
            
            if not arima_model or not xgb_model:
                st.error("모델 파일을 찾을 수 없습니다. 훈련 스크립트를 먼저 실행하세요.")
            else:
                with st.spinner(f"AI가 '{selected_target}'의 미래 가격을 분석 중입니다..."):
                    # 예측 수행
                    last_date = df_master.index[-1]
                    forecast_index = pd.date_range(start=last_date, periods=months_to_predict + 1, freq='MS')[1:]
                    
                    arima_res = arima_model.get_forecast(steps=months_to_predict)
                    arima_pred_idx = arima_res.predicted_mean.values
                    history_idx = df_master[selected_target].values
                    xgb_pred_idx = forecast_xgboost(xgb_model, history_idx, months_to_predict)
                    
                    # 가격 변환 로직
                    if current_price_input > 0:
                        current_index = history_idx[-1]
                        ratio = current_price_input / current_index
                        display_history = pd.Series(history_idx * ratio, index=df_master.index)
                        display_arima = arima_pred_idx * ratio
                        display_xgb = np.array(xgb_pred_idx) * ratio
                        unit_label = price_label
                        fmt = "{:,.0f} 원"
                        
                        # 앙상블 (평균)
                        display_ensemble = (display_arima + display_xgb) / 2
                    else:
                        display_history = df_master[selected_target]
                        display_arima = arima_pred_idx
                        display_xgb = xgb_pred_idx
                        unit_label = "가격 지수 (2020=100)"
                        fmt = "{:.2f}"
                        display_ensemble = (display_arima + display_xgb) / 2

                    # --- 결과 시각화 (핵심) ---
                    
                    # 1. 빅 넘버 (Metric) 표시
                    st.markdown("### 🎯 다음 달 예상 가격")
                    m_col1, m_col2, m_col3 = st.columns(3)
                    
                    next_month_val = display_ensemble[0]
                    current_val = display_history.iloc[-1]
                    delta_val = next_month_val - current_val
                    
                    with m_col1:
                        st.metric(label="AI 앙상블 예측 (평균)", value=fmt.format(next_month_val).replace(" 원",""), delta=f"{delta_val:,.0f}")
                    with m_col2:
                        st.metric(label="ARIMA (통계)", value=fmt.format(display_arima[0]).replace(" 원",""))
                    with m_col3:
                        st.metric(label="XGBoost (머신러닝)", value=fmt.format(display_xgb[0]).replace(" 원",""))
                    
                    st.info(f"💡 AI 분석 결과, 다음 달 {selected_target} 가격은 현재보다 약 **{delta_val:,.0f}원** {'상승' if delta_val > 0 else '하락'}할 것으로 예측됩니다.")

                    # 2. 그래프
                    st.subheader(f"📉 {selected_target} 미래 가격 추세 (향후 {months_to_predict}개월)")
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=display_history.index, y=display_history, mode='lines', line=dict(color='black', width=2), name='실제 가격 (History)'))
                    fig.add_trace(go.Scatter(x=forecast_index, y=display_arima, mode='lines+markers', line=dict(color='#e74c3c', width=2, dash='dot'), name='ARIMA 예측'))
                    fig.add_trace(go.Scatter(x=forecast_index, y=display_xgb, mode='lines+markers', line=dict(color='#3498db', width=2), name='XGBoost 예측'))
                    # 앙상블 라인 추가
                    fig.add_trace(go.Scatter(x=forecast_index, y=display_ensemble, mode='lines', line=dict(color='#2ecc71', width=4), name='AI 앙상블 (최종)'))
                    
                    fig.update_layout(
                        template='plotly_white',
                        xaxis_title='날짜', yaxis_title=unit_label, 
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 3. 상세 표
                    with st.expander("📋 월별 상세 예측 데이터 보기"):
                        forecast_df = pd.DataFrame({
                            '날짜': forecast_index.strftime('%Y-%m'),
                            'AI 앙상블': display_ensemble,
                            'ARIMA': display_arima,
                            'XGBoost': display_xgb
                        })
                        st.dataframe(forecast_df.style.format({'AI 앙상블': fmt, 'ARIMA': fmt, 'XGBoost': fmt}), use_container_width=True)

        else:
            # 초기 화면 (안내)
            st.info("👈 왼쪽 사이드바에서 자재와 규격을 선택하고 '예측 실행' 버튼을 눌러주세요.")
            st.image("https://images.unsplash.com/photo-1541888946425-d81bb19240f5?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80", caption="Smart Construction AI", use_column_width=True)

    # === TAB 2: 데이터 분석 ===
    with tab2:
        st.subheader("📊 경제 지표와의 상관관계 분석")
        st.write("자재 가격과 유가, 환율, 금리 간의 관계를 분석합니다.")
        
        if not df_master.empty:
            df_corr = df_master.reset_index(drop=True)
            corr = df_corr.corr()
            
            # 히트맵 시각화
            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # 설명 추가
            st.markdown("""
            **해석 가이드:**
            * **빨간색 (1.0에 가까움):** 함께 움직이는 강한 양의 상관관계 (예: 유가가 오르면 자재비도 오름)
            * **파란색 (-1.0에 가까움):** 반대로 움직이는 강한 음의 상관관계
            """)