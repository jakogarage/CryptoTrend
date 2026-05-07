import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from datetime import timedelta

# --- CONFIGURAZIONE INTERFACCIA ---
st.set_page_config(page_title="Crypto Analysis Pro", layout="wide")
st.title("🛡️ Crypto Trend Intelligence Tool")
st.sidebar.header("Impostazioni Analisi")

# --- PARAMETRI DI INPUT ---
symbol = st.sidebar.selectbox(
    "Asset da analizzare:",
    ["BTC-USD", "ETH-USD", "SOL-USD", "COMP-USD"]
)
days_to_analyze = st.sidebar.slider("Giorni di storico da scaricare:", 30, 365, 90)
forecast_days = st.sidebar.slider("Orizzonte di previsione (giorni):", 1, 7, 3)

# Parametri Bollinger resi configurabili (e usati per costruire i nomi colonne dinamicamente)
BB_LENGTH = 20
BB_STD = 2.0
bb_col_upper = f"BBU_{BB_LENGTH}_{BB_STD}"
bb_col_lower = f"BBL_{BB_LENGTH}_{BB_STD}"
bb_col_mid   = f"BBM_{BB_LENGTH}_{BB_STD}"

# --- 1. DOWNLOAD E PREPARAZIONE DATI ---
# ttl=3600 -> i dati vengono aggiornati ogni ora invece di restare stagnanti per tutta la sessione
@st.cache_data(ttl=3600)
def load_data(ticker: str, period: int) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=f"{period}d", interval="1d", progress=False)
        if df.empty:
            return pd.DataFrame()
        # Appiattisce il MultiIndex generato dalle versioni moderne di yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        st.error(f"Errore durante il download dei dati: {e}")
        return pd.DataFrame()


data = load_data(symbol, days_to_analyze)

if data.empty:
    st.warning("⚠️ Nessun dato trovato. Controlla la connessione o il simbolo selezionato.")
    st.stop()

# --- 2. CALCOLO INDICATORI TECNICI ---

# RSI (14 periodi): > 70 Ipercomprato | < 30 Ipervenduto
data["RSI"] = ta.rsi(data["Close"], length=14)

# Bande di Bollinger con nomi colonna dinamici
bbands = ta.bbands(data["Close"], length=BB_LENGTH, std=BB_STD)
data = pd.concat([data, bbands], axis=1)

# MACD (Moving Average Convergence Divergence)
macd_result = ta.macd(data["Close"])
data = pd.concat([data, macd_result], axis=1)
macd_col      = "MACD_12_26_9"
macd_sig_col  = "MACDs_12_26_9"
macd_hist_col = "MACDh_12_26_9"

# --- 3. MODELLO DI PREVISIONE (REGRESSIONE POLINOMIALE) ---
df_pred = data.dropna().copy()
X = np.array(range(len(df_pred))).reshape(-1, 1)
y = df_pred["Close"].values

poly  = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
model  = LinearRegression().fit(X_poly, y)

# Previsione futura
future_X      = np.array(range(len(df_pred), len(df_pred) + forecast_days)).reshape(-1, 1)
future_X_poly = poly.transform(future_X)
future_preds  = model.predict(future_X_poly)

# Stima dell'intervallo di confidenza (±1 deviazione standard dei residui)
residuals   = y - model.predict(X_poly)
residual_std = np.std(residuals)
future_upper = future_preds + residual_std
future_lower = future_preds - residual_std

# Date future per il grafico
future_dates = [data.index[-1] + timedelta(days=i) for i in range(1, forecast_days + 1)]

# --- 4. METRICHE IN EVIDENZA ---
current_price = float(data["Close"].iloc[-1])
last_rsi      = float(data["RSI"].iloc[-1])
pred_target   = float(future_preds[-1])
price_delta   = pred_target - current_price

col1, col2, col3, col4 = st.columns(4)
col1.metric("Prezzo Attuale",          f"${current_price:,.2f}")
col2.metric("RSI (14gg)",              f"{last_rsi:.2f}")
col3.metric(f"Target (+{forecast_days}gg)", f"${pred_target:,.2f}", delta=f"{price_delta:+,.2f}")
col4.metric("Volatilità (σ residui)", f"±${residual_std:,.2f}")

# --- 5. GRAFICO PRINCIPALE ---
# Layout con 3 righe: Prezzo+Bollinger | Volume | RSI+MACD
fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    row_heights=[0.55, 0.20, 0.25],
    vertical_spacing=0.04,
    subplot_titles=(
        f"{symbol} — Prezzo & Bande di Bollinger",
        "Volume",
        "RSI & MACD"
    )
)

# ── Riga 1: Candlestick + Bollinger + Previsione ──────────────────────────────
fig.add_trace(
    go.Candlestick(
        x=data.index,
        open=data["Open"], high=data["High"],
        low=data["Low"],   close=data["Close"],
        name="OHLC",
        increasing_line_color="limegreen",
        decreasing_line_color="tomato"
    ),
    row=1, col=1
)

# Banda superiore e inferiore (area ombreggiata)
if bb_col_upper in data.columns and bb_col_lower in data.columns:
    fig.add_trace(
        go.Scatter(
            x=data.index, y=data[bb_col_upper],
            name="BB Superiore", line=dict(color="steelblue", width=1),
            showlegend=True
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=data.index, y=data[bb_col_lower],
            name="BB Inferiore", fill="tonexty",
            fillcolor="rgba(70,130,180,0.15)",
            line=dict(color="steelblue", width=1)
        ),
        row=1, col=1
    )
    if bb_col_mid in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data.index, y=data[bb_col_mid],
                name="BB Media", line=dict(color="steelblue", width=1, dash="dot")
            ),
            row=1, col=1
        )

# Intervallo di confidenza previsione (area ombreggiata)
fig.add_trace(
    go.Scatter(
        x=future_dates, y=future_upper.tolist(),
        line=dict(width=0), showlegend=False
    ),
    row=1, col=1
)
fig.add_trace(
    go.Scatter(
        x=future_dates, y=future_lower.tolist(),
        fill="tonexty", fillcolor="rgba(255,165,0,0.15)",
        line=dict(width=0), name="Intervallo confidenza"
    ),
    row=1, col=1
)

# Linea di previsione centrale
fig.add_trace(
    go.Scatter(
        x=future_dates, y=future_preds.tolist(),
        name="Previsione (trend)",
        line=dict(color="orange", dash="dot", width=2)
    ),
    row=1, col=1
)

# ── Riga 2: Volume ───────────────────────────────────────────────────────────
colors_vol = [
    "limegreen" if c >= o else "tomato"
    for c, o in zip(data["Close"], data["Open"])
]
fig.add_trace(
    go.Bar(
        x=data.index, y=data["Volume"],
        name="Volume", marker_color=colors_vol, showlegend=False
    ),
    row=2, col=1
)

# ── Riga 3: RSI + MACD ───────────────────────────────────────────────────────
fig.add_trace(
    go.Scatter(
        x=data.index, y=data["RSI"],
        name="RSI", line=dict(color="violet", width=1.5)
    ),
    row=3, col=1
)
# Zone RSI overbought/oversold
fig.add_hline(y=70, line=dict(color="tomato",    dash="dash", width=1), row=3, col=1)
fig.add_hline(y=30, line=dict(color="limegreen", dash="dash", width=1), row=3, col=1)

if macd_col in data.columns:
    fig.add_trace(
        go.Scatter(
            x=data.index, y=data[macd_col],
            name="MACD", line=dict(color="cyan", width=1.5)
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=data.index, y=data[macd_sig_col],
            name="Segnale MACD", line=dict(color="orange", width=1.5)
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Bar(
            x=data.index, y=data[macd_hist_col],
            name="Istogramma MACD",
            marker_color=[
                "limegreen" if v >= 0 else "tomato"
                for v in data[macd_hist_col].fillna(0)
            ],
            showlegend=False
        ),
        row=3, col=1
    )

fig.update_layout(
    template="plotly_dark",
    height=850,
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=40, r=40, t=60, b=20)
)
fig.update_yaxes(title_text="Prezzo (USD)", row=1, col=1)
fig.update_yaxes(title_text="Volume",       row=2, col=1)
fig.update_yaxes(title_text="RSI / MACD",   row=3, col=1)

st.plotly_chart(fig, use_container_width=True)

# --- 6. ANALISI RAPIDA TESTUALE ---
st.subheader("💡 Analisi Rapida")

# RSI
if last_rsi > 70:
    st.error("🔴 **RSI Ipercomprato** (>70): pressione di vendita probabile nel breve periodo.")
elif last_rsi < 30:
    st.success("🟢 **RSI Ipervenduto** (<30): possibile rimbalzo tecnico nel breve periodo.")
else:
    st.info(f"🔵 **RSI Neutro** ({last_rsi:.1f}): nessun segnale estremo di ipercomprato/ipervenduto.")

# MACD
if macd_col in data.columns:
    last_macd = float(data[macd_col].iloc[-1])
    last_sig  = float(data[macd_sig_col].iloc[-1])
    if last_macd > last_sig:
        st.success("🟢 **MACD sopra la linea del segnale**: momentum rialzista in corso.")
    else:
        st.error("🔴 **MACD sotto la linea del segnale**: momentum ribassista in corso.")

# Disclaimer previsione
st.caption(
    "⚠️ *La previsione è basata su una regressione polinomiale del trend storico recente "
    "e NON tiene conto di eventi di mercato, news o volatilità improvvisa. "
    "Non costituisce consulenza finanziaria.*"
)
