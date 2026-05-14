# ✈️ CFM56-7B Engine Health Monitor

> AI-powered real-time engine health analytics & predictive maintenance platform for CFM56-7B turbofan engines.

---

## 📸 Overview

CFM56-7B Engine Health Monitor is a Streamlit-based web application that analyzes engine telemetry data using machine learning to detect anomalies, calculate health scores, and provide actionable maintenance recommendations.

---

## 🚀 Features

- **Real-time Health Scoring** — Engine health index (0–100%) with color-coded status: Nominal / Caution / Alert
- **Anomaly Detection** — Isolation Forest ML algorithm to detect abnormal engine parameter readings
- **Interactive Health Bar** — Gradient visualization (Red → Yellow → Green) with live needle marker
- **Parameter Trend Analysis** — Time-series chart with anomaly overlay, color-coded by health status
- **PCA Visualization** — 2D Principal Component Analysis projection to identify data clusters
- **Anomaly Scatter Plot** — Parameter-level anomaly detection with green (normal) / red (anomaly) markers
- **AI Recommendations** — Actionable maintenance guidance based on detected health status
- **Data Export** — Download full analysis or anomaly-only results as CSV

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Isolation Forest, PCA, StandardScaler) |
| Visualization | Plotly |
| File Support | OpenPyXL (XLSX), CSV |

---

## 📦 Installation

### 1. Clone or download the project

```bash
git clone https://github.com/yourrepo/cfm56-engine-monitor.git
cd cfm56-engine-monitor
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run cfm56_engine_health_monitor_v3_fixed.py
```

### 5. Open in browser

```
http://localhost:8501
```

---

## 📂 Project Structure

```
cfm56-engine-monitor/
├── cfm56_engine_health_monitor_v3_fixed.py   # Main application
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

---

## 📋 Data Requirements

Your telemetry data file must meet the following criteria:

| Requirement | Detail |
|---|---|
| Format | CSV or XLSX |
| Minimum rows | 10 data records |
| Numeric columns | At least 2 numeric parameters |
| Optional | A `time` or `date` column for time-series charts |

### Example CSV structure

```
timestamp,EGT,N1,N2,FF,OilTemp,OilPressure
2024-01-01 00:00:00,680,92.1,95.3,2100,88,55
2024-01-01 00:01:00,682,92.3,95.4,2105,89,54
...
```

---

## 🎯 Health Score Interpretation

| Score | Status | Color | Action |
|---|---|---|---|
| 85 – 100% | **NOMINAL** | 🟢 Green | Continue scheduled monitoring |
| 60 – 85% | **CAUTION** | 🟡 Yellow | Increase monitoring, inspect within 7 days |
| 0 – 60% | **ALERT** | 🔴 Red | Immediate inspection, consider grounding |

---

## 🧠 How It Works

1. **Upload** engine telemetry CSV or XLSX file
2. **Preprocessing** — numeric columns are extracted and normalized via `StandardScaler`
3. **Anomaly Detection** — `IsolationForest` (n=100, contamination=5%) flags abnormal readings
4. **Health Score** — calculated as `100 - (anomaly_ratio × 100)`
5. **PCA** — reduces high-dimensional data to 2D for cluster visualization
6. **Output** — health bar, charts, recommendations, and export options

---

## ⚙️ Configuration

In the sidebar you can configure:

- **Aircraft Registration** — e.g. `PK-GIA`, `PK-XXX`
- **Engine Position** — ENG 1 (Left) or ENG 2 (Right)

---

## 📥 Export

| Export | Content |
|---|---|
| Full Analysis CSV | All records with anomaly labels |
| Anomalies Only CSV | Only flagged anomaly records |

---

## 🔧 Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| App not opening | Check if port 8501 is free, or run `streamlit run app.py --server.port 8502` |
| Empty charts | Ensure your file has at least 2 numeric columns and 10+ rows |
| XLSX not reading | Make sure `openpyxl` is installed |

---

## 📄 License

This project is for internal / educational use. CFM56-7B is a registered trademark of CFM International.

---

*Built with ❤️ using Streamlit & Scikit-learn*
