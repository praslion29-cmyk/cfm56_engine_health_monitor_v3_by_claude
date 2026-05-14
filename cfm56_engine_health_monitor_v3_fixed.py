import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="CFM56-7B · Engine Health Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "### CFM56-7B Engine Health Monitoring System\nAdvanced Analytics & Predictive Maintenance Platform"
    }
)

# ===================== CUSTOM CSS =====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap');

    :root {
        --bg-base:       #060b14;
        --bg-panel:      #0c1526;
        --bg-card:       #0f1d35;
        --bg-hover:      #162240;
        --border:        #1e3254;
        --border-bright: #2a4a7f;
        --accent-cyan:   #00d4ff;
        --text-primary:  #e2eaf6;
        --text-muted:    #647fa8;
        --text-dim:      #3d5278;
        --success:       #22c55e;
        --warning:       #f59e0b;
        --danger:        #ef4444;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg-base) !important;
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: var(--bg-panel) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }

    p, li, span, label { color: var(--text-primary); }
    h1, h2, h3, h4 {
        font-family: 'Rajdhani', sans-serif;
        letter-spacing: 0.5px;
        color: var(--text-primary);
    }

    [data-testid="stDecoration"] { display: none !important; }

    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 26px !important;
        color: var(--accent-cyan) !important;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 11px !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase !important;
        color: var(--text-muted) !important;
    }
    [data-testid="stMetricDelta"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 12px !important;
    }
    [data-testid="stMetric"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 18px 20px !important;
    }

    .stDownloadButton > button, .stButton > button {
        background: linear-gradient(135deg, #0f1d35, #162240) !important;
        color: var(--accent-cyan) !important;
        border: 1px solid var(--border-bright) !important;
        border-radius: 6px !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        padding: 8px 20px !important;
        transition: all 0.2s ease !important;
    }
    .stDownloadButton > button:hover, .stButton > button:hover {
        background: var(--bg-hover) !important;
        border-color: var(--accent-cyan) !important;
        box-shadow: 0 0 16px rgba(0,212,255,0.15) !important;
    }

    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 1px dashed var(--border-bright) !important;
        border-radius: 10px !important;
    }

    .stSelectbox > div > div, .stTextInput > div > div > input {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }

    hr { border-color: var(--border) !important; margin: 20px 0 !important; }
    .stDataFrame { background: var(--bg-card) !important; border-radius: 10px !important; }

    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: var(--bg-base); }
    ::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 10px; }

    .section-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: var(--text-muted);
        margin: 28px 0 12px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .section-label::after {
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border);
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(34,197,94,0.4); }
        50%       { opacity: 0.7; box-shadow: 0 0 0 5px rgba(34,197,94,0); }
    }
</style>
""", unsafe_allow_html=True)

# ===================== HEADER =====================
utc_now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(f"""
<div style="background:linear-gradient(180deg,#0c1526 0%,rgba(12,21,38,0) 100%);border-bottom:1px solid #1e3254;padding:20px 32px 18px 32px;margin:-1rem -1rem 0 -1rem;display:flex;align-items:center;gap:20px;">
    <div style="width:46px;height:46px;background:linear-gradient(135deg,#0ea5e9,#00d4ff);border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:22px;box-shadow:0 0 24px rgba(0,212,255,0.3);flex-shrink:0;">
        ✈
    </div>
    <div style="flex:1;">
        <div style="font-family:'Rajdhani',sans-serif;font-size:26px;font-weight:700;letter-spacing:1px;color:#e2eaf6;line-height:1.1;">
            CFM56-7B <span style="color:#00d4ff;">Engine Monitor</span>
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#647fa8;letter-spacing:0.5px;margin-top:3px;">
            REAL-TIME HEALTH ANALYTICS &amp; ANOMALY DETECTION
        </div>
    </div>
    <div style="display:flex;align-items:center;gap:7px;background:rgba(34,197,94,0.08);border:1px solid rgba(34,197,94,0.2);border-radius:20px;padding:5px 14px;font-family:'JetBrains Mono',monospace;font-size:11px;color:#22c55e;">
        <span style="width:7px;height:7px;background:#22c55e;border-radius:50%;display:inline-block;animation:pulse 2s infinite;"></span>
        SYSTEM ONLINE
    </div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#3d5278;text-align:right;flex-shrink:0;">
        <div style="color:#647fa8;margin-bottom:2px;">UTC</div>
        <div>{utc_now}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:3px;font-weight:700;color:#3d5278;text-transform:uppercase;margin:16px 0 14px 0;">
        Configuration
    </div>
    """, unsafe_allow_html=True)

    reg = st.text_input("Aircraft Registration", "PK-XXX", key="reg")
    eng = st.selectbox("Engine Position", ["ENG 1 (Left)", "ENG 2 (Right)"], key="eng")

    st.divider()

    st.markdown("""
    <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:3px;font-weight:700;color:#3d5278;text-transform:uppercase;margin-bottom:14px;">
        Platform Info
    </div>
    <div style="font-family:'Inter',sans-serif;font-size:12.5px;color:#647fa8;line-height:1.8;">
        AI-powered engine health monitoring platform for CFM56-7B turbofan engines.<br><br>
        <span style="color:#00d4ff;font-family:'Rajdhani',sans-serif;font-size:12px;font-weight:600;letter-spacing:1px;">ALGORITHMS</span><br>
        · Isolation Forest (anomaly detection)<br>
        · Principal Component Analysis<br>
        · Real-time parameter scoring<br><br>
        <span style="color:#00d4ff;font-family:'Rajdhani',sans-serif;font-size:12px;font-weight:600;letter-spacing:1px;">CAPABILITIES</span><br>
        · Health index scoring<br>
        · Trend &amp; drift analysis<br>
        · Predictive maintenance alerts<br>
        · CSV / XLSX data export
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(f"""
    <div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#3d5278;">
        Session started<br>
        <span style="color:#647fa8;">{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</span>
    </div>
    """, unsafe_allow_html=True)

# ===================== MAIN CONTENT =====================
st.markdown('<div class="section-label">Data Input</div>', unsafe_allow_html=True)

file = st.file_uploader(
    "Upload engine telemetry data (CSV or XLSX)",
    type=["csv", "xlsx"],
    help="Upload engine ACARS / QAR telemetry data export"
)

if file is not None:
    try:
        df = pd.read_csv(file) if file.name.endswith("csv") else pd.read_excel(file)

        if len(df) == 0:
            st.error("❌ File is empty. Please upload a file with valid data.")
        else:
            st.success(f"✅ Telemetry data loaded — **{len(df):,}** records · **{len(df.columns)}** parameters")

            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

            if len(numeric_cols) < 2:
                st.error("❌ At least 2 numeric columns are required for analysis.")
            else:
                X = df[numeric_cols].dropna()

                if len(X) < 10:
                    st.error("❌ Minimum 10 data points required. Dataset is too small.")
                else:
                    # ML pipeline
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)

                    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
                    preds = model.fit_predict(X_scaled)

                    X = X.copy()
                    X["anomaly"] = preds
                    df.loc[X.index, "anomaly"] = preds
                    df["anomaly_label"] = df["anomaly"].map({1: "Normal", -1: "Anomaly"})

                    anomalies = X[X["anomaly"] == -1]
                    anomaly_ratio = len(anomalies) / len(X)
                    health_score = max(0, 100 - anomaly_ratio * 100)
                    data_quality = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100

                    if health_score > 85:
                        status_text  = "NOMINAL"
                        status_color = "#22c55e"
                        status_bg    = "rgba(34,197,94,0.08)"
                        status_bdr   = "rgba(34,197,94,0.25)"
                    elif health_score > 60:
                        status_text  = "CAUTION"
                        status_color = "#f59e0b"
                        status_bg    = "rgba(245,158,11,0.08)"
                        status_bdr   = "rgba(245,158,11,0.25)"
                    else:
                        status_text  = "ALERT"
                        status_color = "#ef4444"
                        status_bg    = "rgba(239,68,68,0.08)"
                        status_bdr   = "rgba(239,68,68,0.25)"

                    delta_label = "↑ EXCELLENT" if health_score > 85 else ("→ MONITOR" if health_score > 60 else "↓ INSPECT")

                    if health_score <= 33:
                        zone_text  = "CRITICAL ZONE"
                        zone_color = "#ef4444"
                    elif health_score <= 66:
                        zone_text  = "CAUTION ZONE"
                        zone_color = "#f59e0b"
                    else:
                        zone_text  = "NOMINAL ZONE"
                        zone_color = "#22c55e"

                    # ===================== KPI CARDS =====================
                    st.markdown('<div class="section-label">Engine Health Metrics</div>', unsafe_allow_html=True)

                    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                    with kpi1:
                        st.metric("Health Score", f"{health_score:.1f}%", delta=delta_label)
                    with kpi2:
                        st.metric("Data Records", f"{len(df):,}", delta=f"{len(numeric_cols)} params")
                    with kpi3:
                        st.metric("Anomalies", len(anomalies), delta=f"{anomaly_ratio*100:.2f}% rate")
                    with kpi4:
                        st.metric("Data Quality", f"{data_quality:.1f}%", delta="completeness")

                    # ===================== ENGINE STATUS + HEALTH BAR (Plotly) =====================
                    st.markdown('<div class="section-label">Engine Status</div>', unsafe_allow_html=True)

                    stat_left, stat_right = st.columns([1, 3])

                    # Left: status badge via metric-style display
                    with stat_left:
                        st.markdown(f"""
<div style="background:linear-gradient(135deg,#0c1526,#0f1d35);border:1px solid #1e3254;border-left:4px solid {status_color};border-radius:12px;padding:22px 20px;text-align:center;height:100%;">
    <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:3px;color:#3d5278;text-transform:uppercase;margin-bottom:10px;">Engine Status</div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:38px;font-weight:600;color:{status_color};line-height:1;">{health_score:.1f}<span style="font-size:16px;color:#647fa8;">%</span></div>
    <div style="display:inline-block;margin-top:12px;background:{status_bg};border:1px solid {status_bdr};border-radius:6px;padding:4px 14px;font-family:'Rajdhani',sans-serif;font-size:12px;font-weight:700;letter-spacing:3px;color:{status_color};">{status_text}</div>
    <div style="margin-top:10px;font-family:'Rajdhani',sans-serif;font-size:11px;color:#3d5278;">{reg} · {eng}</div>
</div>
""", unsafe_allow_html=True)

                    # Right: Plotly gradient bar (always renders correctly)
                    with stat_right:
                        steps_colors = [
                            (0,   33,  "#ef4444"),
                            (33,  50,  "#f97316"),
                            (50,  66,  "#f59e0b"),
                            (66,  80,  "#84cc16"),
                            (80,  100, "#22c55e"),
                        ]

                        fig_bar = go.Figure()

                        # Gradient segments (background track)
                        for seg_start, seg_end, seg_color in steps_colors:
                            fig_bar.add_shape(
                                type="rect",
                                x0=seg_start, x1=seg_end,
                                y0=0.35, y1=0.65,
                                fillcolor=seg_color,
                                opacity=0.25,
                                line_width=0,
                                layer="below"
                            )

                        # Active filled bar (gradient via segments clipped to health_score)
                        for seg_start, seg_end, seg_color in steps_colors:
                            if health_score <= seg_start:
                                break
                            fill_end = min(health_score, seg_end)
                            fig_bar.add_shape(
                                type="rect",
                                x0=seg_start, x1=fill_end,
                                y0=0.35, y1=0.65,
                                fillcolor=seg_color,
                                opacity=0.95,
                                line_width=0,
                            )

                        # Needle marker
                        fig_bar.add_shape(
                            type="rect",
                            x0=health_score - 0.6, x1=health_score + 0.6,
                            y0=0.2, y1=0.8,
                            fillcolor="white",
                            line_width=0,
                            layer="above"
                        )

                        # Zone labels
                        for x_pos, label, color in [
                            (16.5, "CRITICAL", "#ef4444"),
                            (50,   "CAUTION",  "#f59e0b"),
                            (83,   "NOMINAL",  "#22c55e"),
                        ]:
                            fig_bar.add_annotation(
                                x=x_pos, y=0.12,
                                text=label,
                                showarrow=False,
                                font=dict(family="Rajdhani, sans-serif", size=9, color=color),
                                xanchor="center"
                            )

                        # Score annotation at needle
                        fig_bar.add_annotation(
                            x=health_score, y=0.88,
                            text=f"{health_score:.1f}%",
                            showarrow=False,
                            font=dict(family="JetBrains Mono, monospace", size=11, color="white"),
                            xanchor="center"
                        )

                        # Tick marks at zone boundaries
                        for tick_x in [0, 33, 66, 100]:
                            fig_bar.add_shape(
                                type="line",
                                x0=tick_x, x1=tick_x,
                                y0=0.30, y1=0.70,
                                line=dict(color="#1e3254", width=1.5)
                            )

                        fig_bar.update_layout(
                            xaxis=dict(range=[0, 100], showgrid=False, zeroline=False,
                                       showticklabels=True, tickvals=[0, 33, 66, 100],
                                       ticktext=["0", "33", "66", "100"],
                                       tickfont=dict(family="JetBrains Mono, monospace", size=9, color="#3d5278"),
                                       showline=False),
                            yaxis=dict(range=[0, 1], showgrid=False, zeroline=False,
                                       showticklabels=False, showline=False),
                            paper_bgcolor="rgba(12,21,38,0)",
                            plot_bgcolor="rgba(15,29,53,0)",
                            height=120,
                            margin=dict(l=10, r=10, t=10, b=30),
                            showlegend=False,
                        )

                        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

                        # Info row below bar
                        info_col1, info_col2, info_col3, info_col4 = st.columns(4)
                        info_col1.markdown(f"<div style='font-family:Rajdhani,sans-serif;font-size:10px;letter-spacing:2px;color:#3d5278;text-transform:uppercase;'>Zone</div><div style='font-family:\"JetBrains Mono\",monospace;font-size:13px;color:{zone_color};font-weight:500;'>{zone_text}</div>", unsafe_allow_html=True)
                        info_col2.markdown(f"<div style='font-family:Rajdhani,sans-serif;font-size:10px;letter-spacing:2px;color:#3d5278;text-transform:uppercase;'>Anomaly Rate</div><div style='font-family:\"JetBrains Mono\",monospace;font-size:13px;color:#e2eaf6;'>{anomaly_ratio*100:.2f}%</div>", unsafe_allow_html=True)
                        info_col3.markdown(f"<div style='font-family:Rajdhani,sans-serif;font-size:10px;letter-spacing:2px;color:#3d5278;text-transform:uppercase;'>Records</div><div style='font-family:\"JetBrains Mono\",monospace;font-size:13px;color:#e2eaf6;'>{len(df):,}</div>", unsafe_allow_html=True)
                        info_col4.markdown(f"<div style='font-family:Rajdhani,sans-serif;font-size:10px;letter-spacing:2px;color:#3d5278;text-transform:uppercase;'>Algorithm</div><div style='font-family:\"JetBrains Mono\",monospace;font-size:11px;color:#3d5278;'>ISO FOREST n=100</div>", unsafe_allow_html=True)

                    # Time column detection
                    time_col = None
                    for col in df.columns:
                        if 'time' in col.lower() or 'date' in col.lower():
                            time_col = col
                            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
                            break

                    # Chart color palette based on health score
                    if health_score > 85:
                        trend_line_color = "#22c55e"
                        trend_fill_color = "rgba(34,197,94,0.07)"
                    elif health_score > 60:
                        trend_line_color = "#f59e0b"
                        trend_fill_color = "rgba(245,158,11,0.07)"
                    else:
                        trend_line_color = "#ef4444"
                        trend_fill_color = "rgba(239,68,68,0.07)"

                    chart_layout_base = dict(
                        template='plotly_dark',
                        paper_bgcolor='rgba(12,21,38,0)',
                        plot_bgcolor='rgba(15,29,53,0.4)',
                        font=dict(color='#647fa8', family='JetBrains Mono', size=11),
                        xaxis=dict(gridcolor='#1e3254', linecolor='#1e3254', zerolinecolor='#1e3254'),
                        yaxis=dict(gridcolor='#1e3254', linecolor='#1e3254', zerolinecolor='#1e3254'),
                        margin=dict(l=10, r=10, t=50, b=10),
                        legend=dict(bgcolor='rgba(12,21,38,0.8)', bordercolor='#1e3254', borderwidth=1),
                    )

                    # ===================== PARAMETER TRENDS =====================
                    st.markdown('<div class="section-label">Parameter Trends</div>', unsafe_allow_html=True)

                    param = st.selectbox("Engine Parameter", numeric_cols, help="Select parameter to visualize trend")
                    x_axis = df[time_col] if time_col else df.index

                    # Color each point based on anomaly label
                    param_colors = df.loc[X.index, "anomaly_label"].map(
                        {"Normal": trend_line_color, "Anomaly": "#ef4444"}
                    ).reindex(df.index, fill_value=trend_line_color)

                    fig_trend = go.Figure()

                    # Normal segments as area line
                    fig_trend.add_trace(go.Scatter(
                        x=x_axis,
                        y=df[param],
                        mode='lines',
                        name="Trend",
                        line=dict(color=trend_line_color, width=1.8),
                        fill='tozeroy',
                        fillcolor=trend_fill_color,
                        hovertemplate='<b>' + param + '</b><br>%{y:.3f}<extra></extra>'
                    ))

                    # Anomaly points overlaid in red
                    anom_mask = df.index.isin(anomalies.index)
                    if anom_mask.any():
                        fig_trend.add_trace(go.Scatter(
                            x=x_axis[anom_mask],
                            y=df.loc[anom_mask, param],
                            mode='markers',
                            name='Anomaly',
                            marker=dict(color='#ef4444', size=7, symbol='circle',
                                        line=dict(color='#ff6b6b', width=1)),
                            hovertemplate='<b>ANOMALY</b><br>' + param + ': %{y:.3f}<extra></extra>'
                        ))

                    fig_trend.update_layout(
                        title=dict(text=f"<b>{param}</b> · Trend Over Time", font=dict(family="Rajdhani", size=15, color="#e2eaf6")),
                        xaxis_title="Time" if time_col else "Record Index",
                        yaxis_title=param,
                        hovermode='x unified',
                        height=380,
                        **chart_layout_base
                    )
                    st.plotly_chart(fig_trend, use_container_width=True)

                    # ===================== PCA + ANOMALY =====================
                    st.markdown('<div class="section-label">Multivariate Analysis</div>', unsafe_allow_html=True)

                    pca_col, anom_col = st.columns(2)

                    pca = PCA(n_components=2)
                    X_pca = pca.fit_transform(X_scaled)
                    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
                    pca_df["Status"] = df.loc[X.index, "anomaly_label"].values

                    fig_pca = px.scatter(
                        pca_df, x="PC1", y="PC2", color="Status",
                        color_discrete_map={"Normal": "#22c55e", "Anomaly": "#ef4444"},
                        title="PCA Projection · 2D Data Distribution",
                    )
                    fig_pca.update_traces(marker=dict(size=5, opacity=0.8))
                    fig_pca.update_layout(
                        height=380,
                        title=dict(font=dict(family="Rajdhani", size=14, color="#e2eaf6")),
                        **chart_layout_base
                    )
                    pca_col.plotly_chart(fig_pca, use_container_width=True)

                    with anom_col:
                        anomaly_param = st.selectbox("Parameter for Anomaly View", numeric_cols, key="anomaly_param")

                        fig_anomaly = go.Figure()

                        # Normal points — green
                        normal_mask = df.loc[X.index, "anomaly_label"] == "Normal"
                        fig_anomaly.add_trace(go.Scatter(
                            x=(df.loc[X.index][time_col] if time_col else X.index)[normal_mask],
                            y=df.loc[X.index].loc[normal_mask, anomaly_param],
                            mode='markers',
                            name='Normal',
                            marker=dict(color='#22c55e', size=5, opacity=0.7),
                            hovertemplate='Normal<br>%{y:.3f}<extra></extra>'
                        ))

                        # Anomaly points — red, larger
                        anom_mask2 = df.loc[X.index, "anomaly_label"] == "Anomaly"
                        fig_anomaly.add_trace(go.Scatter(
                            x=(df.loc[X.index][time_col] if time_col else X.index)[anom_mask2],
                            y=df.loc[X.index].loc[anom_mask2, anomaly_param],
                            mode='markers',
                            name='Anomaly',
                            marker=dict(color='#ef4444', size=8, opacity=0.95,
                                        symbol='circle', line=dict(color='#ff6b6b', width=1)),
                            hovertemplate='<b>ANOMALY</b><br>%{y:.3f}<extra></extra>'
                        ))

                        fig_anomaly.update_layout(
                            title=dict(text=f"Anomaly Detection · {anomaly_param}", font=dict(family="Rajdhani", size=14, color="#e2eaf6")),
                            height=380,
                            showlegend=True,
                            **chart_layout_base
                        )
                        st.plotly_chart(fig_anomaly, use_container_width=True)

                    # ===================== ANOMALY TABLE =====================
                    st.markdown('<div class="section-label">Detected Anomalies</div>', unsafe_allow_html=True)

                    if len(anomalies) > 0:
                        st.dataframe(anomalies.head(20), use_container_width=True, height=280)
                        st.caption(f"Showing {min(20, len(anomalies))} of {len(anomalies)} total anomaly records")
                    else:
                        st.info("✅ No anomalies detected — engine operating within normal parameters.")

                    # ===================== RECOMMENDATIONS =====================
                    st.markdown('<div class="section-label">Diagnostics & Recommendations</div>', unsafe_allow_html=True)

                    rec_col1, rec_col2 = st.columns(2)

                    if health_score > 85:
                        rec_icon  = "✅"
                        rec_title = "ENGINE NOMINAL"
                        rec_color = "#22c55e"
                        rec_items = [
                            "All parameters within operational limits",
                            "Continue scheduled monitoring cadence",
                            "Perform maintenance per CFM56 AMM schedule",
                            "No corrective action required"
                        ]
                    elif health_score > 60:
                        rec_icon  = "⚠️"
                        rec_title = "CAUTION — MONITOR"
                        rec_color = "#f59e0b"
                        rec_items = [
                            "Abnormal parameter signatures detected",
                            "Inspect borescope: HPT, LPT blade condition",
                            "Increase monitoring frequency to 12h intervals",
                            "Schedule maintenance within 7-day window"
                        ]
                    else:
                        rec_icon  = "🔴"
                        rec_title = "ALERT — ACTION REQUIRED"
                        rec_color = "#ef4444"
                        rec_items = [
                            "Significant anomaly cluster detected",
                            "Immediate comprehensive borescope inspection",
                            "Consider aircraft AOG / grounding assessment",
                            "Contact MCC and maintenance authority"
                        ]

                    items_html = "".join([
                        f'<div style="display:flex;gap:10px;margin-bottom:8px;">'
                        f'<span style="color:{rec_color};margin-top:1px;">&#9658;</span>'
                        f'<span style="font-size:13px;color:#aabdda;">{item}</span>'
                        f'</div>'
                        for item in rec_items
                    ])

                    with rec_col1:
                        st.markdown(f"""
<div style="background:linear-gradient(135deg,#0c1526,#0f1d35);border:1px solid #1e3254;border-left:3px solid {rec_color};border-radius:10px;padding:20px 22px;">
    <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:3px;font-weight:700;color:{rec_color};margin-bottom:16px;">
        {rec_icon} {rec_title}
    </div>
    {items_html}
</div>
""", unsafe_allow_html=True)

                    # Build summary rows separately to avoid nested f-strings
                    summary_data = [
                        ("Health Score",  f"{health_score:.1f}%"),
                        ("Total Records", f"{len(df):,}"),
                        ("Anomalies",     f"{len(anomalies)} ({anomaly_ratio*100:.2f}%)"),
                        ("Parameters",    str(len(numeric_cols))),
                        ("PCA Variance",  f"{sum(pca.explained_variance_ratio_)*100:.1f}%"),
                        ("Data Quality",  f"{data_quality:.1f}%"),
                    ]
                    summary_rows = "".join([
                        f'<div style="display:flex;justify-content:space-between;align-items:center;padding:9px 0;border-bottom:1px solid #1e3254;">'
                        f'<span style="font-family:\'Rajdhani\',sans-serif;font-size:12px;letter-spacing:1px;color:#647fa8;text-transform:uppercase;">{k}</span>'
                        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:13px;color:#e2eaf6;">{v}</span>'
                        f'</div>'
                        for k, v in summary_data
                    ])

                    with rec_col2:
                        st.markdown(f"""
<div style="background:linear-gradient(135deg,#0c1526,#0f1d35);border:1px solid #1e3254;border-radius:10px;padding:20px 22px;">
    <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:3px;font-weight:700;color:#00d4ff;margin-bottom:16px;">
        &#128202; ANALYSIS SUMMARY
    </div>
    {summary_rows}
</div>
""", unsafe_allow_html=True)

                    # ===================== EXPORT =====================
                    st.markdown('<div class="section-label">Data Export</div>', unsafe_allow_html=True)

                    exp1, exp2 = st.columns(2)
                    with exp1:
                        st.download_button(
                            label="📥 Export Full Analysis (CSV)",
                            data=df.to_csv(index=False),
                            file_name=f"cfm56_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    with exp2:
                        st.download_button(
                            label="📥 Export Anomalies Only (CSV)",
                            data=anomalies.to_csv(index=False),
                            file_name=f"cfm56_anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.caption("Ensure the file is a valid CSV or XLSX with structured telemetry data.")

else:
    # ===================== EMPTY STATE =====================
    st.markdown("""
<div style="background:linear-gradient(135deg,#0c1526,#0f1d35);border:1px dashed #2a4a7f;border-radius:14px;padding:48px;text-align:center;margin:24px 0;">
    <div style="font-size:48px;margin-bottom:16px;">&#9992;&#65039;</div>
    <div style="font-family:'Rajdhani',sans-serif;font-size:22px;font-weight:700;color:#e2eaf6;letter-spacing:1px;margin-bottom:8px;">
        Awaiting Telemetry Data
    </div>
    <div style="font-family:'Inter',sans-serif;font-size:13.5px;color:#647fa8;max-width:420px;margin:0 auto 32px;line-height:1.7;">
        Upload your engine telemetry export to begin health analysis, anomaly detection, and predictive maintenance assessment.
    </div>
    <div style="display:flex;justify-content:center;gap:40px;flex-wrap:wrap;">
        <div style="text-align:left;">
            <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:2px;color:#00d4ff;margin-bottom:10px;">REQUIREMENTS</div>
            <div style="font-family:'Inter',sans-serif;font-size:12.5px;color:#647fa8;line-height:2;">
                &middot; CSV or XLSX format<br>
                &middot; Minimum 10 data records<br>
                &middot; At least 2 numeric parameters
            </div>
        </div>
        <div style="text-align:left;">
            <div style="font-family:'Rajdhani',sans-serif;font-size:11px;letter-spacing:2px;color:#00d4ff;margin-bottom:10px;">ANALYSIS OUTPUT</div>
            <div style="font-family:'Inter',sans-serif;font-size:12.5px;color:#647fa8;line-height:2;">
                &middot; Real-time health index scoring<br>
                &middot; Isolation Forest anomaly detection<br>
                &middot; PCA dimensionality reduction<br>
                &middot; Interactive trend visualization<br>
                &middot; Maintenance recommendations
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
