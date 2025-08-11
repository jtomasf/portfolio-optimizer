# app.py

import streamlit as st
import numpy as np
import pandas as pd
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from helpers import (
    download_price_data,
    calculate_returns_and_cov,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    optimize_portfolio,
    estimate_factors, estimate_portfolio_factors,
    generate_random_portfolios_with_bounds,
    calculate_drawdowns,
    get_ticker_name,
    calculate_performance_metrics, build_summary_dict,
    compute_portfolio_curve,
    calculate_exante_mean_cov,  
    get_risk_free_rate_annual, 
)



st.set_page_config(page_title="Optimizador de Portafolio", layout="wide")
st.title("📈 Optimizador de Portafolios")
st.caption("Construye y compara tu portafolio con una guía simple. Los números se basan en datos históricos y en un modelo estándar de inversión (MPT).")


# --- SECCIÓN 1 y 2: INGRESO DEL PORTAFOLIO BASE + PARÁMETROS DE ANÁLISIS EN PARALELO ---
col_inputs, col_params = st.columns([1.2, 1.8])

with col_inputs:
    st.header("1) Tu Portafolio")
    st.markdown("Ingresa tus activos y pesos. Si no sabes el peso exacto, estima: puedes ajustarlo más tarde.")


    # 💰 Monto total invertido
    portfolio_value = st.number_input(
        "💰 Monto total invertido (USD):", 
        min_value=0.0, value=1000.0, step=1000.0, format="%.0f", 
        placeholder="Ingresa el monto total",  
        help="Este valor se usa para calcular el dollar beta y riesgos monetarios. Puedes cambiarlo."
    )

    num_assets = st.number_input("Cantidad de Activos", min_value=1, max_value=20, value=5, step=1)

    tickers = []
    weights = []

    for i in range(num_assets):
        cols = st.columns([3, 1])
        with cols[0]:
            ticker_input = st.text_input(f"Ticker {i+1}", key=f"ticker_{i}")
            name = get_ticker_name(ticker_input.strip().upper()) if ticker_input else ""
            if name and name != ticker_input:
                st.caption(name)
        with cols[1]:
            weight_input = st.number_input(f"% Peso", min_value=0.0, max_value=100.0, step=0.1, key=f"weight_{i}")
        
        if ticker_input:
            tickers.append(ticker_input.strip().upper())
            weights.append(weight_input)

    # ✅ Validación y resumen visual
    if tickers and weights:
        weights = np.array(weights)
        weight_sum = weights.sum()
        pesos_validos = abs(weight_sum - 100) <= 0.01

        if not pesos_validos:
            st.warning(f"⚠️ Los pesos suman {weight_sum:.2f} %. Puedes ajustarlos manualmente.")
        else:
            st.success("✅ Los pesos del portafolio suman 100 %.")

        # Tabla de resumen
        portfolio_df = pd.DataFrame({
            "Ticker": tickers,
            "Peso (%)": np.round(weights, 2)
        })

        total_row = pd.DataFrame({"Ticker": ["Total"], "Peso (%)": [np.round(weight_sum, 2)]})
        # Mostrar tabla st.dataframe(pd.concat([portfolio_df, total_row], ignore_index=True), use_container_width=True)

        # Para cálculos posteriores, convertir a proporción
        weights = weights / 100
    else:
        pesos_validos = False
        st.info("Ingresa al menos un activo válido para continuar.")



with col_params:
    st.header("⬆️ 2. Parámetros de Análisis")
    st.markdown("**Período:** usa al menos 3 años para una señal más estable. Periodos muy cortos pueden ser ruidosos.")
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

        st.markdown("---")
    
    # 🏦 Tasa libre de riesgo (labels amigables)
    st.subheader("🏦 Tasa libre de riesgo")
    st.caption("Se usa para medir el rendimiento ‘extra’ sobre una inversión segura. Debe estar en la misma moneda que tu cartera (USD).")

    rfr_mode = st.radio(
        "¿Cómo quieres definirla?",
        ["Automática (FRED)", "Manual"],
        horizontal=True,
        help="La opción automática consulta FRED (base de datos oficial de la Fed). Manual te deja escribir un valor anual."
    )

    if rfr_mode == "Automática (FRED)":
        proxy_label = st.selectbox(
            "Elige la referencia (USD):",
            [
                "Letras del Tesoro 3 meses — T-Bill (DGS3MO) ✅ recomendado",
                "SOFR (overnight) — SOFR",
                "Tasa de fondos federales efectiva — DFF",
            ],
            index=0,
            help="T-Bill 3M es el estándar para Sharpe/Markowitz. SOFR/DFF son alternativas de muy corto plazo."
        )

        proxy_map = {
            "Letras del Tesoro 3 meses — T-Bill (DGS3MO) ✅ recomendado": ("DGS3MO", "T-Bill 3M (DGS3MO)"),
            "SOFR (overnight) — SOFR": ("SOFR", "SOFR (overnight)"),
            "Tasa de fondos federales efectiva — DFF": ("DFF", "Fed Funds efectiva (DFF)"),
        }
        proxy_id, pretty_name = proxy_map[proxy_label]

        # Nota breve según proxy
        proxy_notes = {
            "DGS3MO": "Uso típico en la literatura y reportes de performance. Simple y comparable.",
            "SOFR": "Tasa interbancaria overnight garantizada. Muy cercana a ‘libre de riesgo’ a 1 día.",
            "DFF": "Promedio diario de la tasa a la que los bancos se prestan reservas en la Fed.",
        }
        st.caption(f"ℹ️ {proxy_notes[proxy_id]}")

        try:
            rf_val, rf_dt, rf_src, rf_id = get_risk_free_rate_annual(start_date, end_date, proxy=proxy_id)
            risk_free_rate = rf_val  # anual (decimal)
            label_dt = rf_dt.date() if hasattr(rf_dt, "date") else rf_dt
            st.success(f"Usaremos **{pretty_name}**: **{risk_free_rate*100:.2f}%** ({rf_src}, {label_dt})")
            st.caption("La tasa está en **anual**. Para métricas diarias se convierte de forma consistente dentro de los cálculos.")
        except Exception as e:
            st.warning(f"No pudimos traer la tasa automáticamente ({e}). Usaremos 2.00% por defecto.")
            risk_free_rate = 0.02

    else:
        risk_free_rate = st.number_input(
            "Tasa anual (%)",
            min_value=0.0, max_value=15.0, value=2.0, step=0.1,
            help="Escribe una tasa anual simple (por ejemplo 4.0 para 4%)."
        ) / 100
        st.info(f"Usando tasa **manual**: **{risk_free_rate*100:.2f}%**")

    # Guarda para mostrar en otras secciones si quieres
    st.session_state["rfr_label"] = f"{risk_free_rate*100:.2f}% ({'Automática' if rfr_mode.startswith('Automática') else 'Manual'})"




    # 📅 Estrategia de rebalanceo (labels amigables)
    st.subheader("📅 Estrategia de rebalanceo")
    st.caption(
        "Define cada cuánto vuelves a los pesos objetivo. "
        "Si no quieres tocar el portafolio seguido (costos/impuestos), elige **Buy & Hold** o **semestral**."
    )

    rebalance_label = st.selectbox(
        "Modo de rebalanceo del portafolio para las curvas y métricas históricas:",
        [
            "Sin rebalanceo (Buy & Hold) — no toco los pesos",
            "Rebalanceo trimestral — cada 3 meses",
            "Rebalanceo semestral — cada 6 meses",
        ],
        index=0,
        help="El rebalanceo mantiene el riesgo bajo control. Buy & Hold deja que los ganadores pesen más con el tiempo."
    )

    # Mapear a meses
    _reb_map = {
        "Sin rebalanceo (Buy & Hold) — no toco los pesos": 0,
        "Rebalanceo trimestral — cada 3 meses": 3,
        "Rebalanceo semestral — cada 6 meses": 6,
    }

    rebalance_months = _reb_map[rebalance_label]

    # Guardar en sesión para usarlo en Resultados
    st.session_state["rebalance_months"] = rebalance_months
    st.session_state["rebalance_label"] = rebalance_label

    # Mensaje claro
    if rebalance_months == 0:
        st.info("Usaremos **Buy & Hold**: los pesos se dejan derivar (menos transacciones, pero el riesgo puede cambiar).")
    elif rebalance_months == 3:
        st.info("Usaremos **rebalanceo trimestral**: vuelves a los pesos objetivo cada 3 meses.")
    else:
        st.info("Usaremos **rebalanceo semestral**: vuelves a los pesos objetivo cada 6 meses.")

    # Nota breve adicional
    with st.expander("ℹ️ ¿Cuál me conviene?"):
        st.markdown("""
    - **Buy & Hold**: menos costos/impuestos, pero la cartera puede concentrarse en pocos activos con el tiempo.  
    - **Trimestral**: mantiene mejor el perfil de riesgo; más transacciones que semestral.  
    - **Semestral**: punto medio razonable para muchos inversores.  
    """)
        

    # 📌 Benchmark de referencia (labels amigables)
    st.subheader("📌 Benchmark")
    st.caption(
        "Sirve como ‘regla’ para comparar tu portafolio. Si tu cartera es en USD y de acciones USA, "
        "SPY (S&P 500) es una opción simple. Puedes cambiarlo."
    )

    benchmark_enable = st.checkbox(
        "Comparar contra un benchmark",
        value=True,
        help="Desmarca si no quieres comparar con ningún índice/ETF de referencia."
    )

    if benchmark_enable:
        # Presets rápidos y entendibles
        preset = st.selectbox(
            "Elige un benchmark rápido (puedes editar el ticker debajo):",
            [
                "SPY — S&P 500 (Acciones USA)",
                "QQQ — Nasdaq-100 (Acciones USA growth)",
                "ACWI — Acciones globales (MSCI ACWI)",
                "VT — Acciones globales (Total World)",
                "AGG — Bonos USA agregado",
                "IEF — Bonos USA 7-10 años",
                "No está en la lista (escribir abajo)"
            ],
            index=0,
            help="Elige un ETF negociable; así podemos descargar su historial."
        )

        # Sugerir ticker desde el preset (si aplica)
        suggested = "" if preset.startswith("No está") else preset.split(" — ")[0]
        benchmark_ticker = st.text_input(
            "Ticker del benchmark:",
            value=suggested,
            placeholder="Ej: SPY",
            help="Usa un ETF líquido. Nosotros tomamos ‘Adj Close’ (con dividendos) desde Yahoo Finance."
        ).strip().upper()

        # Reglas simples para evitar duplicados/confusiones
        if not benchmark_ticker:
            use_benchmark = False
            st.info("Escribe un ticker para usar un benchmark, o desmarca la casilla para continuar sin benchmark.")
        elif benchmark_ticker in [t.upper() for t in tickers]:
            use_benchmark = False
            st.warning("El benchmark coincide con un activo de tu cartera, así que no lo agregaremos para evitar duplicar la comparación.")
        else:
            use_benchmark = True
            st.success(f"Usaremos **{benchmark_ticker}** como referencia.")

        # Guardar en sesión para usarlo en Resultados
        st.session_state["benchmark_ticker"] = benchmark_ticker
        st.session_state["use_benchmark"] = use_benchmark

        with st.expander("ℹ️ ¿Cuál elijo?"):
            st.markdown("""
    - **SPY**: Acciones grandes de EE. UU. (S&P 500). Útil si tu cartera es mayormente USA.  
    - **QQQ**: Tecnología/crecimiento USA (Nasdaq-100).  
    - **ACWI / VT**: Acciones globales (buena referencia para carteras internacionales).  
    - **AGG / IEF**: Bonos en USD (si tu cartera es de renta fija).  
    > Consejo: intenta que el benchmark represente el **universo** de activos en el que inviertes.
            """)
    else:
        use_benchmark = False
        benchmark_ticker = ""
        st.info("Seguirás sin benchmark: verás solo los resultados del portafolio.")
        st.session_state["benchmark_ticker"] = ""
        st.session_state["use_benchmark"] = False


    # 🎯 Objetivo de optimización (labels amigables)
    st.subheader("🎯 Objetivo de optimización")
    st.caption(
        "El optimizador busca los pesos que maximizan una métrica. "
        "La opción recomendada equilibra retorno y riesgo."
    )

    objective_label = st.selectbox(
        "¿Qué quieres optimizar?",
        [
            "Sharpe (mejor retorno por unidad de riesgo) ✅ recomendado",
            # Futuras opciones posibles (si las implementas):
            # "Volatilidad mínima (riesgo mínimo)",
            # "Retorno máximo (dentro de límites)",
            # "Retorno objetivo (min-vol para un retorno dado)",
        ],
        index=0,
        help="Sharpe = (retorno esperado − tasa libre de riesgo) / volatilidad anual."
    )

    # Guarda un valor 'técnico' simple para usar más abajo si lo necesitas
    st.session_state["objective"] = "sharpe"  # por ahora solo Sharpe está implementado

    with st.expander("ℹ️ ¿Por qué Sharpe? (explicación breve)"):
        st.markdown("""
    - **Sharpe** compara cuánto ‘extra’ ganas sobre una inversión segura por cada unidad de riesgo.  
    - Ayuda a encontrar una cartera **eficiente**: buen equilibrio entre retorno y volatilidad.  
    - En la práctica suele ser el mejor punto de partida para carteras diversificadas.
    """)

        

    num_assets = len(tickers)



        # 📏 Restricciones generales por activo (para la optimización)
    st.subheader("📏 Restricciones generales por activo (para la optimización)")
    st.caption(
    "Aquí eliges el **mínimo** y el **máximo** que puede tener cada activo en tu cartera. "
    "Sirve para evitar pesos demasiado chicos o que un solo activo se lleve casi todo. "
    "Estos límites se usan en toda la app (cálculos, simulación y frontera)."
    )
    with st.expander("¿Cómo sé si mis límites tienen sentido?"):
        st.markdown(
            "- Si tienes **10 activos** y pones **mín 3%**, entre todos suman **30%** → está bien.\n"
            "- Si tienes **5 activos** y pones **máx 10%**, entre todos llegan a **50%** → no alcanza para llegar al 100%.\n"
            "Ajusta los mínimos/máximos hasta que sea posible armar una cartera que sume 100%."
        )



    # --- Presets
    _presets = {
        "Conservador":   (1.0, 15.0),  # min%, max%
        "Equilibrado":   (2.0, 20.0),
        "Concentrado":   (0.0, 35.0),
        "Agresivo":      (0.0, 50.0),  # nuevo preset
        "Personalizado": (None, None),
    }

    # Inicialización (solo la primera vez)
    if "preset_sel" not in st.session_state:
        st.session_state["preset_sel"] = "Equilibrado"
        pmin, pmax = _presets[st.session_state["preset_sel"]]
        st.session_state["global_min_pct"] = float(pmin) if pmin is not None else 0.0
        st.session_state["global_max_pct"] = float(pmax) if pmax is not None else 100.0

    # Callback para aplicar automáticamente el preset al cambiar
    def _apply_preset():
        sel = st.session_state["preset_sel"]
        pmin, pmax = _presets[sel]
        if pmin is not None:
            st.session_state["global_min_pct"] = float(pmin)
        if pmax is not None:
            st.session_state["global_max_pct"] = float(pmax)

    # Selector (auto-aplica con on_change)
    col_p1, _ = st.columns([1.2, 1])
    with col_p1:
        st.selectbox(
            "🧩 Preset de límites",
            list(_presets.keys()),
            key="preset_sel",
            on_change=_apply_preset,
            help="Elige un preset; se aplicará automáticamente. 'Personalizado' te deja mover los sliders libremente."
        )

    # Sliders (leen de session_state y se actualizan cuando cambia el preset)
    global_min_pct = st.slider(
        "🔻 Mínimo por activo (%)",
        0.0, 100.0,
        value=st.session_state.get("global_min_pct", 0.0),
        step=0.5,
        key="global_min_pct",
        help="Evita pesos casi cero. Útil para forzar una diversificación mínima real."
    )
    global_max_pct = st.slider(
        "🔺 Máximo por activo (%)",
        0.0, 100.0,
        value=st.session_state.get("global_max_pct", 100.0),
        step=0.5,
        key="global_max_pct",
        help="Limita la concentración en un solo activo para evitar riesgos excesivos."
    )

    # Convertir a proporción
    global_min = global_min_pct / 100.0
    global_max = global_max_pct / 100.0


    st.caption("Estas restricciones se aplican a la **optimización**, a la **simulación** y al trazado de la **frontera**.")

    # ✅ Chequeos rápidos de factibilidad
    if global_min > global_max:
        st.error("El **mínimo** no puede ser mayor que el **máximo**. Ajusta los deslizadores.")

    feas_min = global_min * num_assets
    feas_max = global_max * num_assets
    if feas_min > 1.0:
        st.error(
            f"Con {num_assets} activos, el mínimo de {global_min:.0%} hace **imposible** llegar al 100 % "
            f"(los mínimos suman {feas_min:.0%}). Reduce el mínimo o usa menos activos."
        )
    elif feas_max < 1.0:
        st.error(
            f"Con {num_assets} activos, el máximo de {global_max:.0%} **no alcanza** el 100 % "
            f"(los máximos suman {feas_max:.0%}). Aumenta el máximo o agrega activos."
        )

    st.markdown("""
    ℹ️ **Recomendación**  
    - Un **mínimo** evita pesos triviales y promueve diversificación real.  
    - Un **máximo** evita concentraciones excesivas en activos con alto rendimiento esperado pero mayor riesgo.

    📚 Valores guía:
    - Mínimo: **1–3 %**
    - Máximo: **10–25 %**
    """)

    min_bounds = [global_min] * num_assets
    max_bounds = [global_max] * num_assets

        # 🔎 Exploración de la frontera eficiente (simulada) — debajo de las restricciones
    st.markdown("#### 🔎 Exploración de la frontera eficiente (simulada)")
    st.caption(
    "Aquí probamos muchas combinaciones de pesos para dibujar una **nube de portafolios** "
    "y la **frontera eficiente** (la línea de los mejores: más retorno para cada nivel de riesgo). "
    "Puedes elegir **cuántos portafolios** simular y cuánta **diversidad** quieres en los pesos."
    )
    with st.expander("Consejos rápidos"):
        st.markdown(
            "- **Más portafolios** → gráfico más suave, pero tarda un poco más.\n"
            "- **Más dispersión** → aparecen combinaciones más extremas (más concentradas)."
        )



    # 1) Tamaño de la nube
    n_portfolios = st.slider(
        "Portafolios simulados para explorar la frontera",
        min_value=1000, max_value=20000, value=st.session_state.get("n_portfolios", 5000), step=1000,
        help="Más portafolios = nube más densa y curva más suave. Puede tardar más."
    )
    st.session_state["n_portfolios"] = n_portfolios

    # 2) Recomendación de dispersión según límites y N
    avg_w_pct = 100.0 / max(1, num_assets)                     # peso 'promedio' 100/N
    max_ratio = st.session_state.get("global_max_pct", global_max*100) / avg_w_pct
    min_ratio = st.session_state.get("global_min_pct", global_min*100) / avg_w_pct

    # Heurística simple: más alto el máximo ⇒ podemos explorar pesos más extremos (↑dispersion).
    # Mínimos altos 'aplanan' los pesos ⇒ bajamos la dispersión.
    base = np.interp(max_ratio, [1.0, 1.5, 3.0, 5.0], [0.08, 0.20, 0.60, 1.20])
    penalty = np.interp(min_ratio, [0.0, 0.5, 1.0, 1.5], [0.00, 0.10, 0.20, 0.30])
    rec_dispersion = float(np.clip(base * (1.0 - penalty), 0.05, 1.50))

    col_disp1, col_disp2 = st.columns([3, 1])
    with col_disp1:
        auto_disp = st.checkbox(
            "Usar la dispersión sugerida automáticamente",
            value=st.session_state.get("auto_disp", False),
            help="La recomendación se ajusta a tus límites mínimo/máximo y cantidad de activos.",
            key="auto_disp"
        )
    with col_disp2:
        st.metric("Sugerencia", f"{rec_dispersion:.2f}")

    # 3) Elegir/aplicar dispersión
    if auto_disp:
        dispersion = rec_dispersion
        st.session_state["dispersion"] = rec_dispersion
    else:
        dispersion = st.slider(
            "Diversidad de pesos simulados",
            0.01, 2.0, st.session_state.get("dispersion", 0.05), step=0.01,
            help=f"Bajo ≈ pesos parejos. Alto ≈ combinaciones extremas. Sugerido: {rec_dispersion:.2f}"
        )
        st.session_state["dispersion"] = dispersion

    st.caption("📝 La simulación respeta los límites mínimo/máximo por activo definidos arriba.")

    # 4) Generar la nube **después** de fijar la dispersión (quita la llamada anterior)
    can_generate = (global_min <= global_max) and (global_min * num_assets <= 1.0) and (global_max * num_assets >= 1.0)
    if can_generate:
        weights_matrix, num_valid_portfolios = generate_random_portfolios_with_bounds(
            num_assets=len(tickers),
            n_portfolios=n_portfolios,
            min_bounds=np.array([global_min] * num_assets),
            max_bounds=np.array([global_max] * num_assets),
            dispersion=dispersion
        )
        if num_valid_portfolios < n_portfolios:
            if num_valid_portfolios == 0:
                st.error("No se pudieron generar portafolios con los límites actuales. Revisa mínimos/máximos.")
            else:
                st.warning(f"⚠️ Solo se generaron {num_valid_portfolios} portafolios válidos dentro de los límites establecidos.")
    else:
        weights_matrix = np.empty((0, num_assets))
        num_valid_portfolios = 0





    # 🧪 Supuesto de Escenario
    st.markdown("### 🧪 Supuesto de Escenario")
    st.markdown(
        "Usa un cambio de **1 día** en el benchmark para estimar el efecto **sistemático (beta)** "
        "sobre tu portafolio. Es una aproximación lineal, útil para sensibilizar rápidamente."
    )

    # Estado inicial
    if "benchmark_move_pct" not in st.session_state:
        st.session_state["benchmark_move_pct"] = -2.0  # en %

    # Presets (↑ del slider) — se aplican automáticamente
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("-5%"): st.session_state["benchmark_move_pct"] = -5.0
    with c2:
        if st.button("-2%"): st.session_state["benchmark_move_pct"] = -2.0
    with c3:
        if st.button("0%"):  st.session_state["benchmark_move_pct"] =  0.0
    with c4:
        if st.button("+2%"): st.session_state["benchmark_move_pct"] =  2.0
    with c5:
        if st.button("+5%"): st.session_state["benchmark_move_pct"] =  5.0

    # Slider (lee/escribe el mismo estado)
    st.slider(
        "📉 Movimiento hipotético del benchmark (%)",
        min_value=-10.0, max_value=10.0,
        value=st.session_state.get("benchmark_move_pct", -2.0),
        step=0.1,
        key="benchmark_move_pct",
        help="Define un movimiento de 1 día del benchmark para estimar el PnL sistemático vía beta."
    )

    # Mantén esta variable (fracción) para los cálculos de PnL
    benchmark_move_pct = st.session_state["benchmark_move_pct"] / 100.0

    # Fórmula renderizada correctamente
    st.latex(r"\text{PnL} \approx \beta_{\text{port}} \times \Delta \text{benchmark} \times \text{valor del portafolio}")

    # Notas rápidas
    st.markdown(
        "- **Lineal y de corto plazo**: no modela convexidades ni compuestos.\n"
        "- Considera **solo el componente beta** (no incluye alpha ni riesgo idiosincrático).\n"
        "- Para horizontes mayores, revisa la **Evolución histórica** con el período que te interese."
    )



    # 🧠 Estado para recordar si ya corriste la optimización
    if "opt_ran" not in st.session_state:
        st.session_state["opt_ran"] = False

    # 🚀 Botón para ejecutar optimización
    run_optimization = st.button(
        "🚀 Calcular portafolios y métricas",
        key="run_opt_btn",
        disabled=not pesos_validos,
        help=("Asegúrate que los pesos sumen 100 % para continuar."
            if not pesos_validos else "Ejecuta la optimización del portafolio.")
    )
    st.caption("Tarda unos segundos. Si cambias algo arriba, vuelve a presionar.")
    if run_optimization:
        st.session_state["opt_ran"] = True



if portfolio_value == 1000.0:
    st.warning("Estás usando el monto de ejemplo ($1000). Te recomendamos ingresar el valor real de tu portafolio.")

st.divider()  # 🔹 Separador visual



# --- SECCIÓN 4: RESULTADOS ---

# Recuperar siempre desde session_state (con fallback seguro)
use_benchmark = st.session_state.get("use_benchmark", False)
benchmark_ticker = st.session_state.get("benchmark_ticker", "").strip().upper()

if st.session_state.get("opt_ran", False):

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

        # Ex-ante para optimización/Frontera: mensual simple, anualizado ×12 (Paleologo/Kritzman style)
        mean_returns, cov_matrix = calculate_exante_mean_cov(price_data, freq="M")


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

        
        # Benchmark (ex-ante con mensual simple ×12)
        if use_benchmark and benchmark_data is not None:
            bench_prices_m = benchmark_data.resample("M").last()
            bench_rets_m   = bench_prices_m.pct_change().dropna()
            benchmark_mean = bench_rets_m.mean() * 12.0
            benchmark_std  = bench_rets_m.std()  * np.sqrt(12.0)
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
            st.dataframe(portfolio_df, use_container_width=True)
        

        # 📊 Comparación de métricas
        metrics_data = {
            "Métrica": ['Retorno Esperado (%)', 'Volatilidad (%)', 'Sharpe Ratio'],
            "Original": [orig_ret * 100, orig_vol * 100, orig_sharpe],
            "Óptimo": [opt_ret * 100, opt_vol * 100, opt_sharpe]
        }

        if use_benchmark:
            metrics_data["Benchmark"] = [benchmark_mean * 100, benchmark_std * 100, benchmark_sharpe]

        df_metrics = pd.DataFrame(metrics_data)
        df_long = df_metrics.melt(id_vars="Métrica", var_name="Portafolio", value_name="Valor")

        # 🎨 Colores personalizados
        custom_colors = {
            "Original": "#E74C3C",    # rojo
            "Óptimo": "#2980B9",      # azul
            "Benchmark": "#95A5A6"    # gris
        }

        fig_bar = px.bar(
            df_long,
            x="Métrica",
            y="Valor",
            color="Portafolio",
            barmode="group",
            text_auto=".2f",
            title="📊 Comparación de Retorno, Volatilidad y Sharpe Ratio",
            color_discrete_map=custom_colors,
            labels={"Valor": "Valor", "Métrica": "Indicador"}
        )

        fig_bar.update_traces(
            textfont_color='black',  # ✅ Color negro para visibilidad
            textposition='auto'      # Alternativa: 'outside' si prefieres todo fuera
        )

        fig_bar.update_layout(
            plot_bgcolor="white",
            xaxis=dict(title="", tickangle=-15),
            yaxis=dict(title=""),
            legend=dict(title="", orientation="h", y=-0.25, x=0.5, xanchor="center"),
            margin=dict(t=60, b=60)
        )

        st.plotly_chart(fig_bar, use_container_width=True)

        # 🧠 Interpretación
        st.markdown("""
        📌 **Interpretación rápida**  
        - El portafolio **óptimo** muestra un mejor Sharpe Ratio, lo que indica un mejor rendimiento ajustado por riesgo.  
        - Puedes evaluar si vale la pena moverse desde tu portafolio actual hacia el óptimo propuesto.  
        - El benchmark te ayuda a ubicar ambos portafolios en relación al mercado.
        """)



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

        # 🔁 Simulación de portafolios aleatorios con Dirichlet


        # Calcular métricas de cada portafolio
        results = np.zeros((3, num_valid_portfolios))
        for i in range(num_valid_portfolios):
            rand_weights = weights_matrix[i]
            port_ret = portfolio_return(rand_weights, mean_returns)
            port_vol = portfolio_volatility(rand_weights, cov_matrix)
            port_sharpe = sharpe_ratio(rand_weights, mean_returns, cov_matrix, risk_free_rate)
            results[0, i] = port_vol
            results[1, i] = port_ret
            results[2, i] = port_sharpe


        df_plot = pd.DataFrame({
            "Riesgo (%)": results[0, :] * 100,
            "Retorno (%)": results[1, :] * 100,
            "Sharpe": results[2, :]
        })


        # 📐 Frontera eficiente por optimización
        target_returns = np.linspace(min(mean_returns), max(mean_returns), 50)
        efficient_vols = []

        for target_return in target_returns:
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w, tr=target_return: portfolio_return(w, mean_returns) - tr}
            ]
            # Usamos los mismos límites definidos para la optimización
            # (ya están definidos arriba como `bounds = tuple(zip(min_bounds, max_bounds))`)
            initial_guess = np.repeat(1 / len(tickers), len(tickers))
            result = minimize(portfolio_volatility, initial_guess,
                            args=(cov_matrix,), method='SLSQP',
                            bounds=bounds, constraints=constraints)
            if result.success:
                efficient_vols.append(result.fun)
            else:
                efficient_vols.append(np.nan)

        efficient_frontier_df = pd.DataFrame({
            "Riesgo (%)": np.array(efficient_vols) * 100,
            "Retorno (%)": target_returns * 100
        })

        # 📊 Crear gráfico Plotly
        fig = go.Figure()

        

        # ➕ Puntos simulados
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
            name='Portafolios Simulados',
            hoverinfo='skip'
        ))

        # ➕ Línea del Mercado de Capitales (CML)
        if risk_free_rate is not None and opt_vol > 0:
            cml_x = [0, opt_vol * 200]  # Hasta 200 % del riesgo óptimo
            cml_y = [risk_free_rate * 100, risk_free_rate * 100 + 2 * (opt_ret - risk_free_rate) * 100]  # misma pendiente
            fig.add_trace(go.Scatter(
                x=cml_x,
                y=cml_y,
                mode='lines',
                line=dict(color='orange', width=2, dash='dash'),
                name='Línea de Mercado de Capitales (CML)',
                hoverinfo='skip'
            ))

        # ➕ Activos individuales
        individual_returns = mean_returns.values * 100
        individual_vols = np.sqrt(np.diag(cov_matrix)) * 100
        fig.add_trace(go.Scatter(
            x=individual_vols,
            y=individual_returns,
            mode='markers+text',
            marker=dict(color='black', size=8, symbol='circle'),
            text=tickers,
            textposition='top center',
            textfont=dict(color='black', size=10),
            name='Activos individuales',
            hovertemplate="Ticker: %{text}<br>Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
        ))

        # ➕ Frontera Eficiente optimizada
        fig.add_trace(go.Scatter(
            x=efficient_frontier_df["Riesgo (%)"],
            y=efficient_frontier_df["Retorno (%)"],
            mode='lines',
            line=dict(color='green', width=3, dash='dash'),
            name='Frontera Eficiente',
            hoverinfo='skip'
        ))

        # ➕ Portafolio original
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

        # ➕ Portafolio óptimo
        fig.add_trace(go.Scatter(
            x=[opt_vol * 100],
            y=[opt_ret * 100],
            mode='markers+text',
            marker=dict(color='blue', size=18, symbol='star'),
            text=['Óptimo'],
            textposition='top center',
            textfont=dict(color="black", size=13),
            name='Óptimo',
            hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
        ))

        # 🔹 Portafolio Libre de Riesgo
        fig.add_trace(go.Scatter(
            x=[0],
            y=[risk_free_rate * 100],
            mode='markers+text',
            marker=dict(color='green', size=13, symbol='cross'),
            text=['Risk-Free'],
            textposition='top center',
            textfont=dict(color="green", size=12),
            name='Risk-Free',
            hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: 0.00%<extra></extra>"
        ))

        # ➕ Benchmark
        if use_benchmark:
            fig.add_trace(go.Scatter(
                x=[benchmark_std * 100],
                y=[benchmark_mean * 100],
                mode='markers+text',
                marker=dict(color='orange', size=12, symbol='diamond'),
                text=[f'{benchmark_ticker.upper()}'],
                textposition='top center',
                textfont=dict(color="black"),
                name='Benchmark',
                hovertemplate="Retorno: %{y:.2f}%<br>Riesgo: %{x:.2f}%<extra></extra>"
            ))



        # Layout
        fig.update_layout(
            title="📈 Frontera Eficiente y Comparación de Portafolios",
            xaxis_title="Volatilidad (Riesgo, %)",
            yaxis_title="Retorno Esperado (%)",
            plot_bgcolor="white",
            width=900,
            height=600,
            legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center")
        )

        # Escalas automáticas para los ejes
        max_riesgo = df_plot["Riesgo (%)"].max()
        max_retorno = max(cml_y) if 'cml_y' in locals() else df_plot["Retorno (%)"].max()
        min_retorno = df_plot["Retorno (%)"].min()
        
        # ➕ Línea horizontal en Y = 0
        fig.add_shape(type="line",
                    x0=0, x1=max_riesgo,
                    y0=0, y1=0,
                    line=dict(color="black", width=2),
                    layer="above")

        # ➕ Línea vertical en X = 0
        fig.add_shape(type="line",
                    x0=0, x1=0,
                    y0=0, y1=max_retorno,
                    line=dict(color="black", width=2),
                    layer="above")


        st.plotly_chart(fig, use_container_width=True)


        # 📊 Estimación de Alpha, Beta y Riesgo Idiosincrático
        st.subheader("📈 Estimación de Alpha, Beta y Riesgo Idiosincrático")

        if use_benchmark:
            log_returns_subset = np.log(price_data / price_data.shift(1)).dropna()
            benchmark_log_returns = np.log(benchmark_data / benchmark_data.shift(1)).dropna()

            alphas, betas, idio_risks = estimate_factors(log_returns_subset, benchmark_log_returns)

            alpha_beta_df = pd.DataFrame({
                "Alpha": pd.Series(alphas),
                "Beta": pd.Series(betas),
                "Riesgo Idiosincrático": pd.Series(idio_risks)
            })

            st.dataframe(alpha_beta_df, use_container_width=True)

            st.markdown("""
            ℹ️ **Interpretación**
            - **Alpha**: rendimiento que no se explica por el movimiento del benchmark. Valores positivos indican desempeño superior.
            - **Beta**: sensibilidad del activo frente al benchmark. Un beta mayor a 1 indica mayor volatilidad relativa.
            - **Riesgo Idiosincrático**: parte del riesgo que no se explica por movimientos del benchmark.
            """)

            # 📉 Mapa de calor de correlación de retornos
            st.subheader("🔗 Matriz de Correlación entre Activos")
            corr_matrix = log_returns_subset.corr()

            fig_corr = px.imshow(
                corr_matrix,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                color_continuous_scale='RdBu_r',
                title="🔗 Mapa de Calor de Correlaciones (Pearson)",
                text_auto=".2f"
            )

            fig_corr.update_layout(
                width=700,
                height=600,
                margin=dict(t=60, b=40, l=40, r=40),
                coloraxis_colorbar=dict(title="Correlación")
            )

            st.plotly_chart(fig_corr, use_container_width=True)

        # 💵 Dollar Beta y Descomposición del Riesgo
            st.subheader("💵 Dollar Beta y Descomposición del Riesgo del Portafolio")

            if use_benchmark:
                # Extraer betas y desvíos estándar idiosincráticos
                beta_values = alpha_beta_df["Beta"].to_numpy()
                idio_std = alpha_beta_df["Riesgo Idiosincrático"].to_numpy()
                specific_vars = idio_std ** 2  # Convertir std a varianza para matriz diagonal

                # Convertir pesos a dólares
            if portfolio_value is None or portfolio_value == 0.0:
                st.warning("⚠️ Por favor, ingresa un monto total invertido válido para continuar con el análisis.")
            else:
                 
                original_dollar_weights = np.array(initial_weights) * portfolio_value
                optimal_dollar_weights = np.array(opt_weights) * portfolio_value

                # Volatilidad del benchmark (anualizada)
                benchmark_volatility = benchmark_log_returns.std() * np.sqrt(252)

                # Dollar Beta: exposición en dólares al benchmark
                dollar_beta_original = np.sum(original_dollar_weights * beta_values)
                dollar_beta_optimal = np.sum(optimal_dollar_weights * beta_values)

                # Riesgo sistemático (beta * σ_market)
                systematic_risk_original = (np.dot(initial_weights, beta_values) * benchmark_volatility)
                systematic_risk_optimal = (np.dot(opt_weights, beta_values) * benchmark_volatility)

                # Riesgo específico: std del componente no explicado (basado en varianzas específicas)
                specific_cov = np.diag(specific_vars)
                specific_risk_original = np.sqrt(np.dot(initial_weights, np.dot(specific_cov, initial_weights)))
                specific_risk_optimal = np.sqrt(np.dot(opt_weights, np.dot(specific_cov, opt_weights)))

                # Riesgo total (desde cov_matrix)
                total_vol_original = portfolio_volatility(initial_weights, cov_matrix)
                total_vol_optimal = portfolio_volatility(opt_weights, cov_matrix)

                # Tabla resumen
                risk_summary = pd.DataFrame({
                    "Portafolio": ["Original", "Óptimo"],
                    "Dollar Beta": [dollar_beta_original, dollar_beta_optimal],
                    "Riesgo Total (%)": [total_vol_original * 100, total_vol_optimal * 100],
                    "Riesgo Sist. (%)": [systematic_risk_original * 100, systematic_risk_optimal * 100],
                    "Riesgo Espec. (%)": [specific_risk_original * 100, specific_risk_optimal * 100],
                })

                st.dataframe(risk_summary, use_container_width=True)

                st.markdown("""
                ℹ️ **Interpretación**
                - **Dollar Beta**: exposición en dólares del portafolio al movimiento del benchmark.
                - **Riesgo Sistemático**: proviene del mercado en general (no diversificable).
                - **Riesgo Específico**: riesgo idiosincrático, atribuible a los activos individuales.
                """)

                # 📉 Simulación de Escenario: Movimiento del Benchmark
            st.subheader("🔮 Simulación de Escenario: Movimiento del Benchmark")

            if use_benchmark:
                
                # Calculamos el impacto sobre el portafolio original y el óptimo
                # (usando la beta estimada de cada portafolio)
                _, beta_orig, _ = estimate_portfolio_factors(initial_weights, log_returns_subset, benchmark_log_returns)
                _, beta_opt,  _ = estimate_portfolio_factors(opt_weights,     log_returns_subset, benchmark_log_returns)

            
            if portfolio_value is None or portfolio_value == 0.0:
                st.warning("⚠️ Por favor, ingresa un monto total invertido válido para continuar con el análisis.")
            else:

                pnl_orig = beta_orig * benchmark_move_pct * portfolio_value
                pnl_opt = beta_opt * benchmark_move_pct * portfolio_value

                st.markdown(f"📌 Escenario: el benchmark **{benchmark_ticker.upper()}** se mueve **{benchmark_move_pct*100:.1f} %**")

                scenario_df = pd.DataFrame({
                    "Portafolio": ["Original", "Óptimo"],
                    "Beta Portafolio": [beta_orig, beta_opt],
                    "PnL Estimado (USD)": [pnl_orig, pnl_opt]
                })

                st.dataframe(scenario_df, use_container_width=True)

                st.markdown("""
                ℹ️ **Interpretación**
                - El PnL es una estimación basada únicamente en la exposición sistemática (beta) al benchmark.
                - No considera movimientos idiosincráticos ni eventos particulares de los activos.
                - Un portafolio con menor beta será menos sensible a movimientos del mercado.
                """)

            # ➕ Evolución histórica comparativa
            st.subheader("📊 Evolución Comparativa de la Inversión")

            # ⚙️ Estrategia elegida arriba
            rebalance_months = st.session_state.get("rebalance_months", 0)
            rebalance_label  = st.session_state.get("rebalance_label", "Sin rebalanceo (Buy & Hold) — no toco los pesos")

            # 1) Normalización por activo (para mostrar series individuales)
            normalized_prices = price_data / price_data.iloc[0] * portfolio_value

            # 2) Curvas del portafolio con la estrategia elegida
            portfolio_orig_curve = compute_portfolio_curve(price_data, initial_weights, portfolio_value, rebalance_months)
            portfolio_opt_curve  = compute_portfolio_curve(price_data, opt_weights,     portfolio_value, rebalance_months)

            # 3) Benchmark normalizado
            benchmark_normalized = benchmark_data / benchmark_data.iloc[0] * portfolio_value
            benchmark_normalized = benchmark_normalized.reindex(portfolio_orig_curve.index).ffill()

            # 4) DataFrame de evolución
            evolution_df = pd.DataFrame({
                "Benchmark": benchmark_normalized,
                "Portafolio Original": portfolio_orig_curve,
                "Portafolio Óptimo": portfolio_opt_curve
            })

            # Activos individuales (visibles desde leyenda)
            for ticker in price_data.columns:
                evolution_df[ticker] = normalized_prices[ticker]

            # 5) Métricas
            metrics_base = calculate_performance_metrics(
                evolution_df["Portafolio Original"],
                benchmark_series=evolution_df["Benchmark"],
                risk_free_rate=risk_free_rate
            )
            metrics_opt = calculate_performance_metrics(
                evolution_df["Portafolio Óptimo"],
                benchmark_series=evolution_df["Benchmark"],
                risk_free_rate=risk_free_rate
            )
            metrics_benchmark = calculate_performance_metrics(
                evolution_df["Benchmark"],
                benchmark_series=evolution_df["Benchmark"],
                risk_free_rate=risk_free_rate
            )

            # 👉 Sobrescribir/añadir métricas EX-ANTE para la tabla grande
            metrics_base["expected_return_ex_ante"] = orig_ret          # dot(w, mean_returns)
            metrics_base["sharpe_ante"]             = orig_sharpe       # (ex-ante)
            # 'sharpe_post' ya viene de calculate_performance_metrics (ex-post)

            metrics_opt["expected_return_ex_ante"]  = opt_ret
            metrics_opt["sharpe_ante"]              = opt_sharpe

            # Para el benchmark usamos su media/vol ya calculada arriba
            metrics_benchmark["expected_return_ex_ante"] = benchmark_mean
            metrics_benchmark["sharpe_ante"]             = benchmark_sharpe


            # 6) Gráfico de evolución
            fig_evol = go.Figure()
            visible_series = ["Benchmark", "Portafolio Original", "Portafolio Óptimo"]

            for col in evolution_df.columns:
                fig_evol.add_trace(go.Scatter(
                    x=evolution_df.index,
                    y=evolution_df[col],
                    mode='lines',
                    name=col,
                    visible=True if col in visible_series else 'legendonly'
                ))

            fig_evol.update_layout(
                title=f"Evolución Histórica de la Inversión — {rebalance_label}",
                xaxis_title="Fecha",
                yaxis_title="Valor",
                template="plotly_white",
                height=500
            )
            st.plotly_chart(fig_evol, use_container_width=True)


            # 7) Drawdowns históricos
            st.subheader("📉 Evolución de Drawdowns Históricos")
            drawdowns_df = pd.DataFrame()
            for col in evolution_df.columns:
                dd, _ = calculate_drawdowns(evolution_df[col])
                drawdowns_df[col] = dd * 100.0

            fig_dd = go.Figure()
            for col in drawdowns_df.columns:
                fig_dd.add_trace(go.Scatter(
                    x=drawdowns_df.index,
                    y=drawdowns_df[col],
                    mode='lines',
                    name=col,
                    visible=True if col in visible_series else 'legendonly'
                ))

            fig_dd.update_layout(
                title="Drawdowns Históricos",
                xaxis_title="Fecha",
                yaxis_title="Drawdown (%)",
                template="plotly_white",
                height=500
            )
            st.plotly_chart(fig_dd, use_container_width=True)

            # 8) Tabla completa de métricas
            st.subheader("📋 Tabla Completa de Métricas: CAGR, Volatilidad, Drawdown Máx.")
            metrics_rows = []
            for col in evolution_df.columns:
                serie = evolution_df[col]
                log_returns = np.log(serie / serie.shift(1)).dropna()
                total_return = serie.iloc[-1] / serie.iloc[0] - 1
                cagr = np.exp(log_returns.mean() * 252) - 1
                volatility = log_returns.std() * np.sqrt(252)
                _, max_drawdown = calculate_drawdowns(serie)

                metrics_rows.append({
                    "Serie": col,
                    "CAGR (%)": cagr * 100,
                    "Retorno Total (%)": total_return * 100,
                    "Volatilidad Anual (%)": volatility * 100,
                    "Max Drawdown (%)": max_drawdown * 100
                })

            metrics_df = pd.DataFrame(metrics_rows).sort_values("CAGR (%)", ascending=False)
            st.dataframe(metrics_df, use_container_width=True, height=500)


                # ===========================
        # 📊 TABLA RESUMEN FINAL (vertical)
        # ===========================
        st.subheader("📋 Resumen Comparativo de Desempeño")

        # 👉 Inyectar métricas EX-ANTE en los dicts de métricas (mantén la tabla chica como ex-ante)
        metrics_base["expected_return_ex_ante"] = orig_ret
        metrics_base["sharpe_ante"] = orig_sharpe

        metrics_opt["expected_return_ex_ante"] = opt_ret
        metrics_opt["sharpe_ante"] = opt_sharpe

        if use_benchmark:
            metrics_benchmark["expected_return_ex_ante"] = benchmark_mean
            metrics_benchmark["sharpe_ante"] = benchmark_sharpe
        else:
            metrics_benchmark["expected_return_ex_ante"] = np.nan
            metrics_benchmark["sharpe_ante"] = np.nan

        # 🧠 Armar tabla (vertical)
        table_data = [
            build_summary_dict("📌 Portafolio Original", metrics_base),
            build_summary_dict("⭐ Máximo Sharpe", metrics_opt),
            build_summary_dict(f"📈 Benchmark ({benchmark_ticker.upper()})", metrics_benchmark, is_benchmark=True)
        ]

        summary_df = pd.DataFrame(table_data).set_index("Portfolio").T  # <- vertical

        # 🔤 Traducciones (filas = índice)
        row_rename = {
            "Start Balance": "Saldo Inicial",
            "End Balance": "Saldo Final",
            "Total Return": "Retorno Total",
            "Annualized Return (CAGR)": "CAGR Anual (%)",
            "Expected Return": "Retorno Esperado (%)",
            "Expected Return (Ex-ante)": "Retorno Esperado (Ex-ante) (%)",
            "Standard Deviation": "Volatilidad Anual (%)",
            "Best Year": "Mejor Año (%)",
            "Worst Year": "Peor Año (%)",
            "Maximum Drawdown": "Máximo Drawdown (%)",
            "Sharpe Ratio (ex-ante)": "Sharpe (Ex-ante)",
            "Sharpe Ratio (ex-post)": "Sharpe (Ex-post)",
            "Sortino Ratio": "Ratio Sortino",
            "Active Return": "Retorno Activo (%)",
            "Tracking Error": "Tracking Error (%)",
            "Information Ratio": "Ratio de Información",
            "Benchmark Correlation": "Correlación con Benchmark"
        }

        translated_df = summary_df.rename(index=row_rename)

        # 👀 Render sin tooltips (porque la tabla es vertical)
        st.dataframe(translated_df, height=600, use_container_width=True)

        # ℹ️ Nota/definiciones bajo la tabla
        with st.expander("ℹ️ Definiciones y notas (click para ver)"):
            st.markdown(r"""
        **Saldo Inicial / Final**: valor de la inversión al inicio y fin del periodo analizado.  
        **CAGR Anual (%)**: rentabilidad anual compuesta calculada sobre la curva histórica.  
        **Retorno Total**: variación porcentual acumulada del inicio al fin.  
        **Retorno Esperado (%)**: *ex-post* anualizado desde la **curva** del portafolio (según la estrategia elegida).  
        **Retorno Esperado (Ex-ante) (%)**: *ex-ante* MPT = \(w' \mu\) usando medias/covarianzas históricas y **asumiendo rebalanceo constante**.  
        **Volatilidad Anual (%)**: desviación estándar anualizada de retornos (log) de la curva.  
        **Mejor/Peor Año (%)**: mejor/peor rendimiento anual observado (con el año entre paréntesis).  
        **Máximo Drawdown (%)**: caída máxima desde un pico hasta un valle.  
        **Sharpe (Ex-ante)**: calculado con retorno esperado *ex-ante* y covarianza (MPT).  
        **Sharpe (Ex-post)**: calculado con medias/volatilidad *ex-post* de la curva histórica.  
        **Ratio Sortino**: retorno ajustado al riesgo considerando solo caídas.  
        **Retorno Activo (%)**: retorno del portafolio menos retorno del benchmark en el periodo.  
        **Tracking Error (%)**: volatilidad del retorno en exceso vs. benchmark.  
        **Ratio de Información**: retorno activo dividido por el tracking error.  
        **Correlación con Benchmark**: correlación de retornos diarios con el benchmark.
        """)
            st.caption(
                f"Nota: el *ex-post* usa la estrategia seleccionada: "
                f"**{st.session_state.get('rebalance_label', 'Sin rebalanceo (Buy & Hold)')}**. "
                "El *ex-ante* asume rebalanceo constante (MPT) y es el que alimenta la optimización y la frontera eficiente."
            )


    except Exception as e:
        st.error(f"Ocurrió un error: {e}")


