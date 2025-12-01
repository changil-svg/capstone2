import pandas as pd
import re
import os

# 현재 실행 폴더 (C:\Capstone2)를 기준으로 파일 경로 설정
BASE_DIR = os.getcwd() 

# --- 1. 날짜 형식 변환 함수 (필수) ---
def convert_ecos_date(date_str):
    if not isinstance(date_str, str): return None
    parts = date_str.split('-')
    if len(parts) != 2: return None
    month_map = {
        'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04', 'May': '05', 'Jun': '06',
        'Jul': '07', 'Aug': '08', 'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'
    }
    month = month_map.get(parts[0])
    year = f"20{parts[1]}" if len(parts[1]) == 2 else parts[1]
    if month and year: return f"{year}.{month}"
    return None

def clean_kosis_date(date_str):
    if not isinstance(date_str, str): return None
    date_str = date_str.strip()
    match = re.search(r'(\d{4}\.\d{2})', date_str) 
    
    if match:
        return match.group(1)
    return None

# --- 2. Y (자재) 데이터 처리 (KOSIS) ---
print("--- Y (자재) 데이터 처리 시작 ---")
try:
    y_file_path = os.path.join(BASE_DIR, '캡스톤2 추출 데이터.csv') 
    df_y = pd.read_csv(y_file_path, header=1, encoding='utf-8-sig')

    filter_column = '계정코드별'
    materials = ['시멘트', '레미콘', '철근및봉강']
    
    df_y_filtered = df_y[df_y[filter_column].str.strip().isin(materials)]
    df_y_filtered = df_y_filtered.drop_duplicates(subset=[filter_column], keep='first')
    df_y_transposed = df_y_filtered.set_index(filter_column).T
    
    df_y_final = df_y_transposed.reset_index().rename(columns={'index': '날짜'})
    df_y_final['날짜'] = df_y_final['날짜'].apply(clean_kosis_date)
    df_y_final = df_y_final.dropna(subset=['날짜'])
    
    # Y 데이터의 '날짜'를 datetime 형식으로 변환 (기준 형식)
    df_y_final['날짜'] = pd.to_datetime(df_y_final['날짜'], format='%Y.%m')
    df_y_final = df_y_final.sort_values(by='날짜')
    
    print("Y (자재) 데이터 처리 완료.")
    df_master = df_y_final.copy()

except Exception as e:
    print(f"[Y 데이터 오류] {e}")
    exit()

# --- 3. X (경제 지표) 데이터 처리 (ECOS) ---
print("\n--- X (경제 지표) 데이터 처리 시작 ---")

x_files_info = [
    {'name': '국제상품가격_원유.csv', 'data_col': '원유 - Dubai', 'rename_to': '유가', 'filter_key': 'Dubai'},
    {'name': '주요국 통화의 대원화환율_환율.csv', 'data_col': '원/미국달러(매매기준율)', 'rename_to': '환율', 'filter_key': '미국달러', 'measure': '평균자료'},
    {'name': '한국은행 기준금리 및 여수신금리_금리.csv', 'data_col': '한국은행 기준금리', 'rename_to': '금리', 'filter_key': '기준금리'}
]

for file_info in x_files_info:
    try:
        x_file_path = os.path.join(BASE_DIR, file_info['name'])
        df_x = pd.read_csv(x_file_path, header=0, encoding='utf-8-sig')
        
        filter_mask = df_x['계정항목'].str.contains(file_info['filter_key'], na=False)
        if 'measure' in file_info:
             filter_mask = filter_mask & (df_x['측정항목'] == file_info['measure'])

        df_x_filtered = df_x[filter_mask]
        
        df_x_transposed = df_x_filtered.T
        df_x_transposed.columns = [file_info['rename_to']]
        df_x_final = df_x_transposed.reset_index().rename(columns={'index': '날짜'})
        
        df_x_final['날짜'] = df_x_final['날짜'].apply(convert_ecos_date)
        df_x_final = df_x_final.dropna(subset=['날짜'])
        
        # (!!!) 수정: X 데이터의 '날짜' 컬럼을 Y 데이터와 동일하게 datetime 형식으로 변환
        df_x_final['날짜'] = pd.to_datetime(df_x_final['날짜'], format='%Y.%m', errors='coerce')


        df_x_final = df_x_final[['날짜', file_info['rename_to']]]
        
        # 날짜 형식이 동일하므로 이제 병합 가능
        df_master = pd.merge(df_master, df_x_final, on='날짜', how='left')
        print(f"  > '{file_info['rename_to']}' 데이터 병합 완료.")

    except Exception as e:
        print(f"[X 데이터 오류] '{file_info['name']}' 병합 실패: {e}")
        # 오류 발생 시 스크립트 종료 (안전)
        exit()


# --- 4. 최종 마스터 파일 저장 ---
print("\n--- 최종 데이터 확인 및 저장 ---")

cols_to_numeric = ['시멘트', '레미콘', '철근및봉강', '유가', '환율', '금리']
for col in cols_to_numeric:
    if col in df_master.columns:
        if df_master[col].dtype == 'object':
             df_master[col] = df_master[col].astype(str).str.replace(',', '')
        
        df_master[col] = pd.to_numeric(df_master[col], errors='coerce')

print(f"\n[숫자 변환 후] 결측치(NaN) 개수:\n{df_master.isnull().sum()}")

df_master = df_master.ffill()
df_master = df_master.dropna()

output_file = 'master_data.csv'
df_master.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n[성공] 모든 데이터가 '{output_file}' 파일로 저장되었습니다.")