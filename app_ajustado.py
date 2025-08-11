# app.py

import streamlit as st
import numpy as np
import pandas as pd
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
import plotly.graph_objects as go

from helpers import (
    download_price_data,
    calculate_returns_and_cov,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    optimize_portfolio
)

import matplotlib.pyplot as plt

st.set_page_config(page_title="Optimizador de Portafolio", layout="wide")
st.title("\U0001F4CA Calculadora de Optimización de Portafolio (MPT)")

# --- SECCIÓN 1: INGRESO DEL PORTAFOLIO BASE ---
st.header("⬆️ 1. Ingreso del Portafolio Base")

tickers_input = st.text_input("\U0001f522 Tickers (separados por coma):", value="ESGV,FTEC,QQQM,SOXX,KOMP,XLY,FLCH,VUG,IAUM,FLIN")
tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

weights = []

default_weights = np.round(np.repeat(100 / len(tickers), len(tickers)), 2) if tickers else []


if tickers:
    col_input1, col_input2 = st.columns(2)
    with col_input1:
        st.markdown("🧮 Ingreso de pesos por activo:")
        for i, ticker in enumerate(tickers):
            w = st.number_input(f"Peso % para {ticker}:", min_value=0.0, max_value=100.0, value=default_weights[i], step=0.1, key=f"peso_{ticker}")
            weights.append(w)
    with col_input2:
        st.markdown("📏 Restricciones generales por activo:")
        global_min = st.slider("🔻 Mínimo por activo (%)", 0.0, 100.0, 0.0, step=0.5) / 100
        global_max = st.slider("🔺 Máximo por activo (%)", 0.0, 100.0, 100.0, step=0.5) / 100

        st.markdown("""
        ℹ️ **Recomendación**  
        Una restricción mínima evita que el optimizador asigne pesos triviales a ciertos activos, promoviendo diversificación real.  
        Una restricción máxima impide una concentración excesiva en activos con alta rentabilidad esperada pero también alto riesgo.

        📚 Según *Advanced Portfolio Management* (Paleologo), valores comunes:
        - Mínimo: entre **1 % y 3 %**
        - Máximo: entre **10 % y 25 %**
        """)

    normalize_weights = st.checkbox("⚖️ Normalizar automáticamente a 100 %", value=True)
    if normalize_weights:
        weights = np.array(weights)
        weights = weights / weights.sum()
    else:
        weights = np.array(weights) / 100
        total_peso = weights.sum()
        if not np.isclose(total_peso, 1.0, atol=0.01):
            st.warning(f"⚠️ Los pesos suman {total_peso*100:.2f} %. Puedes ajustarlos o activar la normalización.")

    min_bounds = [global_min] * len(tickers)
    max_bounds = [global_max] * len(tickers)

    portfolio_df = pd.DataFrame({
        "Ticker": tickers,
        "Peso (%)": np.round(weights * 100, 2),
        "Mínimo (%)": np.round(np.array(min_bounds) * 100, 2),
        "Máximo (%)": np.round(np.array(max_bounds) * 100, 2)
    })
    st.dataframe(portfolio_df, use_container_width=True)
else:
    st.warning("Por favor, ingresa al menos un ticker válido para continuar.")


# --- SECCIÓN 2: PARÁMETROS DE ANÁLISIS ---
st.header("⬆️ 2. Parámetros de Análisis")

# Método de selección de fechas
date_mode = st.radio("\U0001f5d3️ ¿Cómo deseas definir el período de análisis?", ["Manual", "Automático"])

if date_mode == "Manual":
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("\U0001f4c5 Fecha de inicio:", value=date.today() - timedelta(days=365*5))
    with col2:
        end_date = st.date_input("\U0001f4c5 Fecha de fin:", value=date.today())
else:
    period = st.selectbox("\U0001f4c6 Selecciona el período:", ["3 meses", "1 año", "3 años", "5 años"])
    end_date = date.today()
    if period == "3 meses":
        start_date = end_date - relativedelta(months=3)
    elif period == "1 año":
        start_date = end_date - relativedelta(years=1)
    elif period == "3 años":
        start_date = end_date - relativedelta(years=3)
    else:
        start_date = end_date - relativedelta(years=5)

    st.info(f"Período seleccionado: **{start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}**")

rfr_option = st.radio("\U0001f4b0 Tasa libre de riesgo:", ["Manual", "Automática (FRED)"])
if rfr_option == "Manual":
    risk_free_rate = st.number_input("Tasa libre de riesgo anual (%):", min_value=0.0, max_value=10.0, value=2.0, step=0.1) / 100
else:
    st.warning("⚠️ FRED aún no implementado. Usando 2 % por defecto.")
    risk_free_rate = 0.02

    st.markdown("---")
benchmark_ticker = st.text_input("📌 Benchmark (opcional, para comparar):", value="SPY")
use_benchmark = benchmark_ticker.strip().upper() not in tickers


objective = st.selectbox("🎯 Objetivo de optimización:", ["Maximizar Sharpe Ratio"])
n_portfolios = st.slider("🎲 Número de portafolios simulados para la Frontera Eficiente:", 
                         min_value=1000, max_value=20000, value=5000, step=1000)

run_optimization = st.button("🚀 Ejecutar Optimización")

# --- SECCIÓN 4: RESULTADOS ---
if run_optimization:
    st.header("⬆️ 4. Resultados del Portafolio Optimizado")

    try:
        all_tickers = tickers.copy()
        if use_benchmark:
            all_tickers.append(benchmark_ticker.strip().upper())

        price_data = download_price_data(all_tickers, start_date, end_date)

        # Separar benchmark si se usa
        benchmark_returns = None
        if use_benchmark:
            benchmark_data = price_data[benchmark_ticker.strip().upper()].copy()
            price_data = price_data.drop(columns=[benchmark_ticker.strip().upper()])

        log_returns, mean_returns, cov_matrix = calculate_returns_and_cov(price_data)

        initial_weights = weights
        bounds = tuple(zip(min_bounds, max_bounds))
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})

        result = optimize_portfolio(initial_weights, mean_returns, cov_matrix, risk_free_rate, bounds, constraints)
        opt_weights = result.x

        # Métricas optimizado
        opt_ret = portfolio_return(opt_weights, mean_returns)
        opt_vol = portfolio_volatility(opt_weights, cov_matrix)
        opt_sharpe = sharpe_ratio(opt_weights, mean_returns, cov_matrix, risk_free_rate)

        # Métricas original
        orig_ret = portfolio_return(initial_weights, mean_returns)
        orig_vol = portfolio_volatility(initial_weights, cov_matrix)
        orig_sharpe = sharpe_ratio(initial_weights, mean_returns, cov_matrix, risk_free_rate)

        # Benchmark
        if use_benchmark and benchmark_data is not None:
            benchmark_log_returns = np.log(benchmark_data / benchmark_data.shift(1)).dropna()
            benchmark_mean = benchmark_log_returns.mean() * 252
            benchmark_std = benchmark_log_returns.std() * np.sqrt(252)
            benchmark_sharpe = (benchmark_mean - risk_free_rate) / benchmark_std

        # Visualización
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("✅ Portafolio Óptimo")
            st.write(f"\U0001f4c8 Retorno Esperado: {opt_ret:.2%}")
            st.write(f"\U0001f4c9 Volatilidad: {opt_vol:.2%}")
            st.write(f"⭐ Sharpe Ratio: {opt_sharpe:.4f}")
            opt_df = pd.DataFrame({"Ticker": tickers, "Peso Óptimo (%)": np.round(opt_weights * 100, 2)})
            st.dataframe(opt_df, use_container_width=True)

        with col2:
            st.subheader("\U0001f4e6 Portafolio Original")
            st.write(f"\U0001f4c8 Retorno Esperado: {orig_ret:.2%}")
            st.write(f"\U0001f4c9 Volatilidad: {orig_vol:.2%}")
            st.write(f"⭐ Sharpe Ratio: {orig_sharpe:.4f}")

        # Comparación de métricas
        st.subheader("📊 Comparación de Métricas Original vs Óptimo" + (" y Benchmark" if use_benchmark else ""))

        metrics = ['Retorno Esperado', 'Volatilidad', 'Sharpe Ratio']
        original = [orig_ret, orig_vol, orig_sharpe]
        optimal = [opt_ret, opt_vol, opt_sharpe]
        benchmark = [benchmark_mean, benchmark_std, benchmark_sharpe] if use_benchmark else None

        x = np.arange(len(metrics))
        n_bars = 2 + (1 if use_benchmark else 0)
        width = 0.8 / n_bars

        fig2, ax2 = plt.subplots()
        ax2.bar(x - width, original, width, label='Original', color='orange')
        ax2.bar(x, optimal, width, label='Óptimo', color='blue')
        if use_benchmark:
            ax2.bar(x + width, benchmark, width, label=f'Benchmark ({benchmark_ticker.upper()})', color='gray')
        ax2.set_ylabel('Valor')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics)
        ax2.legend()
        ax2.grid(axis='y', linestyle='--', alpha=0.6)
        st.pyplot(fig2)

        # 📋 Tabla resumen de métricas
        metrics_data = {
            "Portafolio": ["Original", "Óptimo"],
            "Retorno Esperado (%)": [orig_ret * 100, opt_ret * 100],
            "Volatilidad (%)": [orig_vol * 100, opt_vol * 100],
            "Sharpe Ratio": [orig_sharpe, opt_sharpe]
        }

        if use_benchmark:
            metrics_data["Portafolio"].append(f"Benchmark ({benchmark_ticker.upper()})")
            metrics_data["Retorno Esperado (%)"].append(benchmark_mean * 100)
            metrics_data["Volatilidad (%)"].append(benchmark_std * 100)
            metrics_data["Sharpe Ratio"].append(benchmark_sharpe)

        summary_df = pd.DataFrame(metrics_data)
        st.subheader("📋 Tabla Resumen de Métricas")
        st.dataframe(summary_df, use_container_width=True)

        # Botón para descargar como CSV
        csv = summary_df.to_csv(index=False).encode('utf-8')
        st.download_button(
        label="⬇️ Descargar tabla de métricas (.csv)",
        data=csv,
        file_name='resumen_metricas_portafolio.csv',
        mime='text/csv'
        )

        # Frontera Eficiente con Plotly

        st.subheader("📈 Comparación Visual de Portafolios")

        # Simulación frontera eficiente
        results = np.zeros((3, n_portfolios))
        for i in range(n_portfolios):
            rand_weights = np.random.random(len(tickers))
            rand_weights /= np.sum(rand_weights)
            port_ret = portfolio_return(rand_weights, mean_returns)
            port_vol = portfolio_volatility(rand_weights, cov_matrix)
            port_sharpe = sharpe_ratio(rand_weights, mean_returns, cov_matrix, risk_free_rate)
            results[0, i] = port_vol
            results[1, i] = port_ret
            results[2, i] = port_sharpe

        # Crear gráfico Plotly
        df_plot = pd.DataFrame({
            "Riesgo (%)": results[0, :] * 100,
            "Retorno (%)": results[1, :] * 100,
            "Sharpe": results[2, :]
        })

        fig = go.Figure()

        # Agregar puntos simulados (Frontera)
        fig.add_trace(go.Scatter(
            x=df_plot["Riesgo (%)"],
            y=df_plot["Retorno (%)"],
            mode='markers',
            marker=dict(
                color=df_plot["Sharpe"],
                colorscale='Viridis',
                colorbar=dict(title="Sharpe"),
                size=6,
                opacity=0.6
            ),
            name='Frontera Eficiente',
            hoverinfo='skip'
        ))

        # Agregar punto portafolio original
        fig.add_trace(go.Scatter(
            x=[orig_vol * 100],
            y=[orig_ret * 100],
            mode='markers+text',
            marker=dict(color='red', size=14, symbol='x'),
            text=['Original'],
            textposition='top center',
            textfont=dict(color="black"),
            name='Original',
            hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
        ))

        # Agregar punto portafolio óptimo
        fig.add_trace(go.Scatter(
            x=[opt_vol * 100],
            y=[opt_ret * 100],
            mode='markers+text',
            marker=dict(color='gold', size=16, symbol='star'),
            text=['Óptimo'],
            textposition='top center',
            textfont=dict(color="black"),
            name='Óptimo',
            hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
        ))

        # Agregar punto Benchmark
        if use_benchmark:
            fig.add_trace(go.Scatter(
                x=[benchmark_std * 100],
                y=[benchmark_mean * 100],
                mode='markers+text',
                marker=dict(color='black', size=12, symbol='diamond'),
                text=[f'{benchmark_ticker.upper()}'],
                textposition='top center',
                textfont=dict(color="black"),
                name='Benchmark',
                hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
            ))

        fig.update_layout(
            title="📈 Frontera Eficiente y Comparación de Portafolios",
            xaxis_title="Volatilidad (Riesgo, %)",
            yaxis_title="Retorno Esperado (%)",
            plot_bgcolor="white",
            width=900,
            height=600,
            legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center")
        )

        st.plotly_chart(fig, use_container_width=True)


    except Exception as e:
        st.error(f"Ocurrió un error: {e}")


