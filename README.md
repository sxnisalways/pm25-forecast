# ระบบพยากรณ์ฝุ่น PM2.5 แบบ Real-time (Zero-Cost Production Architecture)

ระบบพยากรณ์ฝุ่น PM2.5 ล่วงหน้า 48 ชั่วโมง สำหรับพื้นที่ **บางแสน, ชลบุรี** (`13.2848°N, 100.9248°E`) ใช้ข้อมูลเปิดฟรีจาก Open-Meteo API, โมเดล **XGBoost Quantile Regression (`p10`, `p50`, `p90`)**, Explainable AI (**SHAP TreeExplainer**), รันอัตโนมัติทุก 3 ชั่วโมงด้วย **GitHub Actions** และแสดงผลบนเว็บแอป **React + Vite + Tailwind CSS + Recharts** พร้อม Deploy ขึ้น **Vercel**

## โครงสร้างโปรเจกต์

```text
pm25-forecast/
├── ml/
│   ├── config.json              # พิกัดพื้นที่ ค่าพารามิเตอร์โมเดล และเกณฑ์มาตรฐาน
│   ├── config.py                # ตัวโหลด config
│   ├── data_fetcher.py          # ดึงข้อมูลจาก Open-Meteo Air Quality & Weather API
│   ├── features.py              # Feature Engineering (Lag, Rolling, Wind Vector, Cyclical Time)
│   ├── train.py                 # เทรน XGBoost Quantile Regression + TimeSeriesSplit (5 folds)
│   ├── predict.py               # พยากรณ์ Recursive 48 ชม. + SHAP + ช่วงออกกำลังกายแนะนำ
│   ├── requirements.txt
│   └── models/                  # xgb_p10.json, xgb_p50.json, xgb_p90.json, metrics.json
├── .github/workflows/
│   └── update_forecast.yml      # GitHub Actions รันทุก 3 ชั่วโมง (cron: '0 */3 * * *')
└── web/
    ├── public/data/forecast.json
    ├── src/
    └── vercel.json
```

## การเปลี่ยนพิกัดพื้นที่

แก้ไขไฟล์ `ml/config.json` ในส่วน `location` แล้วรัน `python ml/train.py` และ `python ml/predict.py` ใหม่

## การรันในเครื่อง (Local)

```bash
# 1) ติดตั้งและเทรนโมเดล
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r ml/requirements.txt
python ml/train.py
python ml/predict.py

# 2) รันเว็บแอป
cd web
npm install
npm run dev
```

## การ Deploy ขึ้น Vercel (ฟรี)

1. Push โปรเจกต์นี้ขึ้น GitHub repository
2. ไปที่ **GitHub → Settings → Actions → General → Workflow permissions** เลือก **Read and write permissions** เพื่อให้ GitHub Actions commit ไฟล์ `web/public/data/forecast.json` กลับเข้า repo ได้
3. เชื่อมต่อ repository ใน Vercel และตั้งค่า **Root Directory** เป็น `web`
4. กด Deploy (ทุกครั้งที่ GitHub Actions อัปเดต `forecast.json` Vercel จะ redeploy ให้อัตโนมัติ)

> หมายเหตุ: ข้อมูล PM2.5 มาจากแบบจำลองบรรยากาศ Open-Meteo (CAMS) ไม่ใช่ค่าจากสถานีวัดภาคพื้นดินโดยตรง
