import pandas as pd
import numpy as np
import requests
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
import joblib
import os
import matplotlib.pyplot as plt

# --- การตั้งค่าพื้นฐาน ---
MODEL_FILE = 'bleaching_ai_model.joblib'
DATA_FILE = 'final_data_for_ai.csv'
LAT_KOH_MUN = 12.6142  # 12 องศา 36 51 เหนือ
LON_KOH_MUN = 101.7511 # ระยอง

# --- 1. ระบบเรียนรู้และจดจำ (AI Learning & Memory) ---
def initialize_ai():
    # ตรวจสอบว่ามีข้อมูลต้นฉบับไหม
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Error: Could not find {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    df['Date'] = pd.to_datetime(df['Date'])
    df['DOY'] = df['Date'].dt.dayofyear
    
    # Feature Engineering: สร้างตัวแปรเดียว "TSI" (SST + ครึ่งหนึ่งของความร้อนสะสม DHW)
    df['TSI'] = df['SST_Celsius'] + (df['DHW'] * 0.5)
    
    # เก็บไฟล์ข้อมูลที่ประมวลผลแล้ว
    df.to_csv('final_data_with_tsi.csv', index=False)

    # ระบบจดจำ: ถ้าเคยเทรนแล้วให้โหลดมาใช้ ถ้ายังไม่เคยให้เทรนใหม่ทั้งหมด
    if os.path.exists(MODEL_FILE):
        print("AI Memory: Loading existing model knowledge...")
        model = joblib.load(MODEL_FILE)
    else:
        print("AI Learning: Training on all data from file...")
        X = df[['DOY']].values
        y = df['TSI'].values
        
        # ใช้ Random Forest เทรนข้อมูลทั้งหมด
        model = RandomForestRegressor(n_estimators=1000, random_state=42)
        model.fit(X, y)
        
        # บันทึกความจำลงไฟล์
        joblib.dump(model, MODEL_FILE)
        print(f"AI Memory: Knowledge saved to '{MODEL_FILE}'")
    
    return model

# --- 2. ดึงข้อมูลจริงจาก NOAA (API) ---
def fetch_noaa_current_status(lat, lon):
    print(f"Fetching actual ocean data from NOAA...")
    # ข้อมูล NOAA มักจะอัปเดตย้อนหลัง 2 วัน
    target_date = (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%dT00:00:00Z')
    
    sst_url = f"https://pae-paha.pacioos.hawaii.edu/erddap/griddap/noaa_crw_sst_v3_1.json?sst[({target_date})][({lat})][({lon})]"
    dhw_url = f"https://pae-paha.pacioos.hawaii.edu/erddap/griddap/noaa_crw_dhw_v3_1.json?dhw[({target_date})][({lat})][({lon})]"
    
    try:
        sst = requests.get(sst_url, timeout=10).json()['table']['rows'][0][1]
        dhw = requests.get(dhw_url, timeout=10).json()['table']['rows'][0][1]
        return float(sst), float(dhw)
    except Exception as e:
        print(f"API Connection Error: {e}")
        # กรณี API ล่ม ให้ดึงค่าเฉลี่ยล่าสุดจาก CSV มาเป็นฐาน
        temp_df = pd.read_csv('final_data_with_tsi.csv')
        return temp_df['SST_Celsius'].iloc[-1], temp_df['DHW'].iloc[-1]

# --- 3. วิเคราะห์ความเสี่ยง (%) ---
def get_risk_percentage(tsi_val):
    # เกณฑ์ความเสี่ยง: 28°C(0%) -> 30.5°C(35%) -> 31.5°C(80%) -> 33.0°C(100%)
    xp = [28.0, 30.5, 31.5, 33.0]
    fp = [0, 35, 80, 100]
    return np.interp(tsi_val, xp, fp)

# --- 4. ฟังก์ชันสร้างกราฟ ---
def plot_bleaching_forecast(forecast_df):
    plt.figure(figsize=(12, 6))
    
    # พล็อตกราฟ TSI
    ax1 = plt.gca()
    ax1.plot(forecast_df['Date'], forecast_df['Predicted_TSI'], color='blue', marker='o', label='Predicted TSI')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Thermal Stress Index (TSI)', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    
    # สร้างแกน Y ที่สองสำหรับ % ความเสี่ยง
    ax2 = ax1.twinx()
    ax2.bar(forecast_df['Date'], forecast_df['Risk_Percentage'], color='orange', alpha=0.3, label='Risk %')
    ax2.set_ylabel('Risk Percentage (%)', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(0, 105)
    
    # เส้นขีดแบ่งระดับอันตราย (Threshold)
    ax2.axhline(y=80, color='red', linestyle='--', alpha=0.5, label='High Risk (80%)')

    plt.title('30-Day Bleaching Risk Forecast: Koh Mun Nai')
    plt.xticks(rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # รวมคำอธิบายกราฟ
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig('bleaching_forecast_plot.png')
    print("Graph saved as 'bleaching_forecast_plot.png'")
    plt.show()

# --- 5. เริ่มการทำงานหลัก ---
if __name__ == "__main__":
    # เรียกใช้ AI
    bleaching_ai = initialize_ai()
    
    # ดึงสถานะปัจจุบันของเกาะมันใน
    current_sst, current_dhw = fetch_noaa_current_status(LAT_KOH_MUN, LON_KOH_MUN)
    current_tsi = current_sst + (current_dhw * 0.5)
    current_risk = get_risk_percentage(current_tsi)
    
    print("\n" + "="*60)
    print(f"Location Analysis: Koh Mun Nai, Rayong")
    print(f"Actual SST Today: {current_sst:.2f} C | Actual DHW: {current_dhw:.2f}")
    print(f"Thermal Stress Index (TSI): {current_tsi:.2f}")
    print(f"Risk Percentage: {current_risk:.2f}%")
    print("="*60)

    # พยากรณ์รายวันล่วงหน้า 30 วัน
    print(f"{'Date':<15} | {'TSI (Forecast)':<15} | {'Risk (%)':<15}")
    print("-" * 55)
    
    daily_forecasts = []
    base_date = datetime.now()

    for i in range(1, 31):
        future_date = base_date + timedelta(days=i)
        f_doy = future_date.timetuple().tm_yday
        
        # ใช้ความจำ AI ทำนาย TSI ตามฤดูกาล
        pred_tsi = bleaching_ai.predict([[f_doy]])[0]
        pred_risk = get_risk_percentage(pred_tsi)
        
        daily_forecasts.append({
            'Date': future_date,
            'Date_Str': future_date.strftime('%Y-%m-%d'),
            'Predicted_TSI': round(pred_tsi, 3),
            'Risk_Percentage': round(pred_risk, 2)
        })
        
        print(f"{future_date.strftime('%d/%m/%Y'):<15} | {pred_tsi:<15.3f} | {pred_risk:<15.2f}%")

    # บันทึกและแสดงกราฟ
    forecast_df = pd.DataFrame(daily_forecasts)
    forecast_df.to_csv('daily_forecast_30days.csv', index=False)
    
    print("-" * 55)
    print("Daily forecast saved to 'daily_forecast_30days.csv'")
    
    plot_bleaching_forecast(forecast_df)