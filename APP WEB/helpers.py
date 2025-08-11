# helpers.py

import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
import streamlit as st


# 📥 Función: Descargar precios ajustados desde Yahoo Finance
def download_price_data(tickers, start_date, end_date):
    price_data = pd.DataFrame()
    for ticker in tickers:
        data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
        price_data[ticker] = data["Adj Close"]
    return price_data.dropna()

# 📈 Función: Calcular retornos logarítmicos y matriz de covarianza anual
def calculate_returns_and_cov(price_data):
    log_returns = np.log(price_data / price_data.shift(1)).dropna()
    mean_returns = log_returns.mean() * 252
    cov_matrix = log_returns.cov() * 252
    return log_returns, mean_returns, cov_matrix

# 📊 Funciones de métricas del portafolio
def portfolio_return(weights, mean_returns):
    return np.dot(weights, mean_returns)

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    port_return = portfolio_return(weights, mean_returns)
    port_vol = portfolio_volatility(weights, cov_matrix)
    return (port_return - risk_free_rate) / port_vol

# 🎯 Función objetivo para maximizar Sharpe (negativo porque minimize)
def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    return -sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate)

# 🧠 Optimización usando SLSQP
def optimize_portfolio(initial_weights, mean_returns, cov_matrix, risk_free_rate, bounds, constraints):
    result = minimize(
        negative_sharpe,
        initial_weights,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )
    return result


# 📊 Estimación de Alpha, Beta y Riesgo Idiosincrático para activos
def estimate_factors(log_returns, benchmark_log_returns):
    alphas = {}
    betas = {}
    idio_risks = {}

    for ticker in log_returns.columns:
        y = log_returns[ticker]
        x = benchmark_log_returns
        x = sm.add_constant(x)

        model = sm.OLS(y, x).fit()
        alphas[ticker] = model.params['const']
        betas[ticker] = model.params[benchmark_log_returns.name]
        idio_risks[ticker] = np.std(model.resid) * np.sqrt(252)

    return alphas, betas, idio_risks

# 📊 Estimación de factores para un portafolio (opcional)
def estimate_portfolio_factors(weights, log_returns, benchmark_log_returns):
    portfolio_returns = np.dot(log_returns, weights)
    x = sm.add_constant(benchmark_log_returns)
    model = sm.OLS(portfolio_returns, x).fit()

    alpha = model.params['const']
    beta = model.params[benchmark_log_returns.name]
    idio_risk = np.std(model.resid) * np.sqrt(252)

    return alpha, beta, idio_risk

# 🎲 Generación de portafolios aleatorios con restricciones
def generate_random_portfolios_with_bounds(
    num_assets, n_portfolios, min_bounds, max_bounds, dispersion=1.0, seed=None
):
    """
    Genera portafolios dentro de [min_bounds, max_bounds] SIN rechazo:
      1) Reserva los mínimos.
      2) Reparte el remanente proporcional a la 'capacidad' (max - min) usando Dirichlet.
         - 'dispersion' controla la concentración: alto => más extremos; bajo => más balanceados.
    Devuelve: (portfolios, n_generados)
    """
    min_bounds = np.asarray(min_bounds, dtype=float)
    max_bounds = np.asarray(max_bounds, dtype=float)

    # Chequeo de factibilidad rápida
    if min_bounds.sum() - 1.0 > 1e-12 or max_bounds.sum() + 1e-12 < 1.0:
        return np.empty((0, num_assets)), 0

    if seed is not None:
        np.random.seed(int(seed))

    remaining = 1.0 - min_bounds.sum()
    remaining = max(0.0, remaining)  # por si hay redondeos

    capacity = max_bounds - min_bounds
    cap_total = capacity.sum()

    # Si falta "capacidad" para alojar el remanente, es infactible
    if remaining - cap_total > 1e-12:
        return np.empty((0, num_assets)), 0

    # Mapear 'dispersion' a concentración de Dirichlet (alpha)
    disp = float(np.clip(dispersion, 0.01, 2.0))
    alpha_conc = 1.0 / (disp ** 2)        # bajo disp => alpha grande => pesos más parejos
    alpha_vec = np.full(num_assets, alpha_conc, dtype=float)

    portfolios = np.zeros((n_portfolios, num_assets), dtype=float)

    for i in range(n_portfolios):
        if remaining == 0.0 or cap_total == 0.0:
            portfolios[i] = min_bounds.copy()
            continue

        v = np.random.dirichlet(alpha_vec)  # base aleatoria
        v = v * capacity                     # ponderar por capacidad (para no pasar max)
        s = v.sum()
        alloc = np.zeros_like(v) if s <= 0.0 else (v / s)

        w = min_bounds + remaining * alloc
        w = np.clip(w, min_bounds, max_bounds)

        # Renormalizar suave a 1 por si hay pequeños errores numéricos
        sum_w = w.sum()
        if sum_w > 0:
            w /= sum_w

        portfolios[i] = w

    return portfolios, n_portfolios


def calculate_drawdowns(series):
    """Calcula el drawdown histórico de una serie de precios normalizada."""
    peak = series.cummax()
    drawdown = (series - peak) / peak
    max_drawdown = drawdown.min()
    return drawdown, max_drawdown


@st.cache_data(show_spinner=False)
def get_ticker_name(ticker):
    """
    Devuelve el nombre corto (shortName) del ticker usando yfinance.
    Usa cache para evitar múltiples llamadas a la API.
    """
    try:
        info = yf.Ticker(ticker).info
        return info.get("shortName", ticker)
    except:
        return ticker


def calculate_performance_metrics(series, benchmark_series=None, risk_free_rate=0.0):
    # Retornos logarítmicos
    log_returns = np.log(series / series.shift(1)).dropna()

    # Duración real en años
    delta_years = (series.index[-1] - series.index[0]).days / 365.25

    # Métricas base
    cumulative_return = series.iloc[-1] / series.iloc[0] - 1
    expected_return = log_returns.mean() * 252  # anualizado
    cagr = np.exp(log_returns.mean() * 252) - 1
    volatility = log_returns.std() * np.sqrt(252)
    sharpe = (log_returns.mean() - risk_free_rate / 252) / log_returns.std() * np.sqrt(252)

    # Drawdown
    drawdown = (series / series.cummax() - 1).min()

    # Best / worst year
    yearly_returns = log_returns.resample("Y").sum().apply(np.exp) - 1
    yearly_returns.index = yearly_returns.index.year
    if len(yearly_returns) == 1:
        best_year_value = worst_year_value = yearly_returns.iloc[0]
        best_year_label = worst_year_label = "único año"
    else:
        best_year_value = yearly_returns.max()
        worst_year_value = yearly_returns.min()
        best_year_label = yearly_returns.idxmax()
        worst_year_label = yearly_returns.idxmin()

    # Métricas contra benchmark
    if benchmark_series is not None:
        benchmark_log_returns = np.log(benchmark_series / benchmark_series.shift(1)).dropna()
        excess_returns = log_returns - benchmark_log_returns
        tracking_error = excess_returns.std() * np.sqrt(252)
        info_ratio = excess_returns.mean() / tracking_error if tracking_error != 0 else 0
        active_return = cumulative_return - (benchmark_series.iloc[-1] / benchmark_series.iloc[0] - 1)
        correlation = log_returns.corr(benchmark_log_returns)
    else:
        tracking_error = info_ratio = active_return = correlation = np.nan

    return {
        "start_balance": series.iloc[0],
        "end_balance": series.iloc[-1],
        "cagr": cagr,
        "expected_return": expected_return,
        "volatility": volatility,
        "best_year": best_year_value,
        "best_year_label": best_year_label,
        "worst_year": worst_year_value,
        "worst_year_label": worst_year_label,
        "max_drawdown": drawdown,
        "sharpe_ante": sharpe,
        "sharpe_post": sharpe,
        "sortino": log_returns[log_returns < 0].std() * np.sqrt(252) if log_returns[log_returns < 0].std() != 0 else np.nan,
        "active_return": active_return,
        "tracking_error": tracking_error,
        "info_ratio": info_ratio,
        "correlation": correlation,
        "total_return": cumulative_return,
    }

def build_summary_dict(name, metrics, is_benchmark=False):
    return {
        "Portfolio": name,
        "Start Balance": f"${metrics['start_balance']:,.0f}",
        "End Balance": f"${metrics['end_balance']:,.0f}",
        "Annualized Return (CAGR)": f"{metrics['cagr']*100:.2f}%",
        "Total Return": f"{metrics['total_return']*100:.2f}%",
        "Expected Return": f"{metrics['expected_return']*100:.2f}%",

        # 👇 NUEVA FILA
        "Expected Return (Ex-ante)": f"{metrics.get('expected_return_ex_ante', np.nan)*100:.2f}%",

        "Standard Deviation": f"{metrics['volatility']*100:.2f}%",
        "Best Year": f"{metrics['best_year']*100:.2f}% ({metrics['best_year_label']})",
        "Worst Year": f"{metrics['worst_year']*100:.2f}% ({metrics['worst_year_label']})",
        "Maximum Drawdown": f"{metrics['max_drawdown']*100:.2f}%",

        # 👇 Sharpe (ex-ante) lo tomaremos del valor que inyectamos en app.py
        "Sharpe Ratio (ex-ante)": f"{metrics.get('sharpe_ante', np.nan):.2f}",
        "Sharpe Ratio (ex-post)": f"{metrics.get('sharpe_post', np.nan):.2f}",

        "Sortino Ratio": f"{metrics['sortino']:.2f}",
        "Active Return": "N/A" if is_benchmark else f"{metrics['active_return']*100:.2f}%",
        "Tracking Error": "N/A" if is_benchmark else f"{metrics['tracking_error']*100:.2f}%",
        "Information Ratio": "N/A" if is_benchmark else f"{metrics['info_ratio']:.2f}",
        "Benchmark Correlation": f"{metrics['correlation']:.2f}" if not np.isnan(metrics['correlation']) else "N/A",
    }




def compute_portfolio_curve(price_df: pd.DataFrame, weights, initial_value: float, rebalance_months: int) -> pd.Series:
    """
    Construye la curva del portafolio con:
    - rebalance_months = 0  -> Buy & Hold (sin rebalanceo)
    - rebalance_months = 3  -> Rebalanceo trimestral
    - rebalance_months = 6  -> Rebalanceo semestral
    """
    # Retornos simples con primer día = 0 para conservar el largo del índice
    returns = price_df.pct_change().fillna(0.0)

    dates = returns.index
    curve = np.empty(len(dates), dtype=float)
    curve[0] = float(initial_value)

    target_w = np.array(weights, dtype=float)
    target_w = target_w / target_w.sum()

    current_w = target_w.copy()
    last_reb_date = dates[0]

    for i in range(1, len(dates)):
        date = dates[i]

        # Rebalanceo periódico
        if rebalance_months > 0:
            months_since = (date.year - last_reb_date.year) * 12 + (date.month - last_reb_date.month)
            if months_since >= rebalance_months:
                current_w = target_w.copy()
                last_reb_date = date

        r = returns.iloc[i].values
        port_ret = float(np.dot(current_w, r))
        curve[i] = curve[i - 1] * (1.0 + port_ret)

        # Buy & Hold: actualizar pesos por deriva
        if rebalance_months == 0:
            gross = current_w * (1.0 + r)
            denom = gross.sum()
            if denom > 0:
                current_w = gross / denom  # nuevos pesos después del día
            # si denom <= 0 (muy raro), deja current_w como está

    return pd.Series(curve, index=dates, name="Portfolio")

def calculate_exante_mean_cov(price_data: pd.DataFrame, freq: str = "M"):
    """
    Media (aritmética) y covarianza para MPT usando retornos simples agregados.
    Por defecto: mensual (freq="M"), anualización ×12.
    """
    if freq != "M":
        raise ValueError("Por ahora solo se admite freq='M' para el ex-ante.")

    prices_m = price_data.resample("M").last()
    rets_m = prices_m.pct_change().dropna()

    mean_ann = rets_m.mean() * 12.0            # media aritmética anual
    cov_ann  = rets_m.cov() * 12.0             # covarianza anual

    return mean_ann, cov_ann

# --- RISK-FREE HELPERS ---
# helpers.py
import datetime as _dt
from datetime import timedelta as _td
try:
    from pandas_datareader import data as _pdr
except Exception:
    _pdr = None

def _fetch_fred_series(series_id, start_date, end_date):
    if _pdr is None:
        raise RuntimeError("pandas_datareader no disponible para FRED")
    s = _pdr.DataReader(series_id, "fred", start_date, end_date)
    return s.squeeze().dropna()

def get_risk_free_rate_annual(start_date, end_date, proxy="DGS3MO"):
    """
    Devuelve (rf_anual_decimal, fecha_ultimo_dato, fuente, id_usado).
    proxy ∈ {'DGS3MO','SOFR','DFF'}
    """
    # normalizar fechas y ampliar ventana
    if not isinstance(start_date, _dt.date):
        start_date = _dt.date(start_date.year, start_date.month, start_date.day)
    if not isinstance(end_date, _dt.date):
        end_date = _dt.date(end_date.year, end_date.month, end_date.day)

    start = start_date - _td(days=180)
    end = end_date

    # 1) FRED
    try:
        s = _fetch_fred_series(proxy, start, end)
        last_val = float(s.iloc[-1]) / 100.0  # FRED viene en %
        last_dt = s.index[-1]
        return last_val, last_dt, f"FRED:{proxy}", proxy
    except Exception:
        pass

    # 2) Fallbacks explícitos
    try:
        import yfinance as yf
        if proxy == "DGS3MO":
            yf_s = yf.download("^IRX", start=start, end=end, auto_adjust=False, progress=False)
            last_val = float(yf_s["Adj Close"].dropna().iloc[-1]) / 100.0
            last_dt = yf_s.index[-1]
            return last_val, last_dt, "Yahoo:^IRX", "DGS3MO"
        elif proxy in ("SOFR", "DFF"):
            # Sin equivalente fiable en Yahoo: no fingimos.
            # Propagamos un fallback claro para que la UI avise.
            raise RuntimeError(f"No fallback confiable para {proxy}.")
    except Exception:
        pass

    # 3) Último recurso
    return 0.02, _dt.date.today(), "Fallback:2%", proxy


