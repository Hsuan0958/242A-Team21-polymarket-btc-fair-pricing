"""Portfolio engine and data checks for the IEOR 242A decision study."""

import heapq
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

KEY = ["market_id", "horizon_days", "forecast_utc", "split"]
STAMP = [
    "forecast_utc",
    "expiry_utc",
    "market_observed_utc",
    "label_available_utc",
    "btc_spot_available_utc",
    "garch_state_through_utc",
    "garch_fit_through_utc",
]
START = 10000.0


@dataclass(frozen=True)
class Policy:
    signal: str = "bs"
    # Monetary inputs are dollars per share. Spread is the full width.
    fee: float = 0.005
    spread: float = 0.02
    kelly: float = 0.25
    fixed: float = 0.0  # positive values replace Kelly with a dollar stake
    vol_scale: float = 1.0
    weight: float = 1.0  # weight on forecast, remainder on market probability
    contract_cap: float = 0.02
    expiry_cap: float = 0.10
    max_age: float = 60.0
    timing: str = "quote_safe"
    confidence_power: float = 1.0
    price_floor: float = 0.0
    min_edge: float = 0.0
    min_changes: int = 0
    reinvest: bool = True
    max_shares: float = float("inf")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_data(folder):
    d = pd.read_csv(folder / "btc_model_panel.csv", dtype={"market_id": str})
    for c in STAMP:
        d[c] = pd.to_datetime(d[c], utc=True)
    require(not d.duplicated(KEY[:2]).any(), "duplicate contract/horizon")
    for a, b in [
        ("market_observed_utc", "forecast_utc"),
        ("btc_spot_available_utc", "forecast_utc"),
        ("garch_fit_through_utc", "garch_state_through_utc"),
        ("expiry_utc", "label_available_utc"),
    ]:
        require((d[a] <= d[b]).all(), f"time ordering {a}/{b}")
    for early, late in [("train", "validation"), ("validation", "test")]:
        require(
            d.loc[d.split == early, "label_available_utc"].max()
            < d.loc[d.split == late, "market_observed_utc"].min(),
            "split overlap",
        )
    d = d[d.split.isin(["validation", "test"])].copy()
    require(
        (d.forecast_utc < d.expiry_utc).all() and d.resolved_yes.isin([0, 1]).all(), "invalid event"
    )
    require(
        d.market_yes_probability.between(0, 1).all()
        and np.allclose(d.no_history_implied_price, 1 - d.market_yes_probability),
        "invalid market reference",
    )
    require((d.garch_state_through_utc <= d.market_observed_utc).all(), "GARCH state too recent")
    # Only the optional quote-time BS calculation needs the hourly archive.
    if not (folder / "binance_btcusdt_hourly.csv.gz").exists():
        return d
    hours = (
        pd.read_csv(folder / "binance_btcusdt_hourly.csv.gz", parse_dates=["available_utc"])
        .set_index("available_utc")
        .close_usdt
    )
    t = d.market_observed_utc.dt.floor("h")
    closes = np.stack(
        [hours.reindex(t - pd.Timedelta(days=i)).to_numpy() for i in range(30, -1, -1)]
    )
    require(np.isfinite(closes).all() and (closes > 0).all(), "missing historical hourly close")
    d["safe_spot_time"] = t
    d["safe_spot"] = closes[-1]
    d["safe_vol"] = np.diff(np.log(closes), axis=0).std(axis=0, ddof=1) * np.sqrt(365.0)
    return d


def attach_predictions(d, path):
    """Each provided split/horizon must be complete. Optional models share rows."""
    m = (
        path.copy()
        if isinstance(path, pd.DataFrame)
        else pd.read_csv(path, dtype={"market_id": str})
    )
    cols = [c for c in m if c.startswith("p_")]
    require(
        bool(cols) and len(m) > 0 and set(KEY + ["prediction_asof_utc"]) <= set(m),
        "missing prediction keys, timestamps or p_* columns",
    )
    for c in ["forecast_utc", "prediction_asof_utc"]:
        m[c] = pd.to_datetime(m[c], utc=True, errors="raise")
    require(not m.duplicated(KEY).any(), "duplicate prediction keys")
    require(
        all(pd.to_numeric(m[c], errors="raise").between(0, 1).all() for c in cols),
        "invalid probabilities",
    )
    join = d.merge(
        m[KEY + ["prediction_asof_utc"] + cols],
        on=KEY,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    used = join[join._merge == "both"]
    require(len(used) == len(m), "unknown prediction keys or split")
    require((used.prediction_asof_utc <= used.forecast_utc).all(), "predictions use future inputs")
    for (s, h), g in used.groupby(["split", "horizon_days"]):
        require(
            len(g) == len(d[(d.split == s) & (d.horizon_days == h)]), "incomplete prediction group"
        )
    return join.drop(columns="_merge"), cols


def prob(d, p):
    market = d.market_yes_probability.to_numpy()
    if p.signal in ("cash", "market", "favorite"):
        return market
    if p.signal.startswith("p_"):
        return p.weight * d[p.signal].to_numpy() + (1 - p.weight) * market
    if p.timing == "scheduled" and p.vol_scale == 1.0:
        col = "bs_garch_r_zero_probability" if p.signal == "garch" else "bs_r_zero_probability"
        return p.weight * d[col].to_numpy() + (1 - p.weight) * market
    if p.timing == "quote_safe":
        require(
            "safe_spot" in d and "safe_vol" in d,
            'Quote-time BS requires the hourly archive. Use timing="scheduled" for the report.',
        )
        spot, vol = d.safe_spot, d.safe_vol
        years = (d.expiry_utc - d.market_observed_utc).dt.total_seconds() / (365 * 86400)
    else:
        spot, vol, years = d.btc_spot_usdt, d.realized_vol_30d_ann, d.time_to_expiry_years
    if p.signal == "garch":
        vol = d.garch_vol_ann
    scale = vol * p.vol_scale * np.sqrt(years)
    estimate = ndtr(np.log(spot / d.strike) / scale - scale / 2)
    return np.asarray(p.weight * estimate + (1 - p.weight) * market)


def simulate(d, p, detail=False, *, cost_band=None):
    """One split/horizon, one independent bankroll. Settle known labels before entry."""
    d = d.sort_values(["forecast_utc", "market_id"]).reset_index(drop=True)
    m = d.market_yes_probability.to_numpy()
    q = prob(d, p)
    require(np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all(), "invalid forecast")
    if p.confidence_power != 1.0:
        q = expit(p.confidence_power * logit(q))
    cost = p.fee + p.spread / 2
    yes = q - m - cost
    no = (1 - q) - (1 - m) - cost
    buy_yes = yes >= no if p.signal != "favorite" else m >= 0.5
    c = np.where(buy_yes, m, 1 - m) + cost
    edge = np.where(buy_yes, yes, no)
    eligible = (edge > 1e-12) if p.signal != "favorite" else (np.abs(m - 0.5) > 1e-12)
    eligible &= (
        (c > 0) & (c < 1) & (d.market_age_minutes.to_numpy() <= p.max_age) & (p.signal != "cash")
    )
    if cost_band is not None:
        lo, hi = cost_band
        require(0 <= lo <= hi <= 1, "invalid all-in cost band")
        eligible &= (c >= lo - 1e-12) & (c <= hi + 1e-12)
    ref = np.where(buy_yes, m, 1 - m)
    eligible &= (ref >= p.price_floor - 1e-12) & (ref <= 1 - p.price_floor + 1e-12)
    if p.min_edge:
        eligible &= edge >= p.min_edge - 1e-12
    if p.min_changes:
        eligible &= d.clob_price_changes_24h.to_numpy() >= p.min_changes
    fraction = np.zeros(len(d))
    fraction[eligible] = np.minimum(
        p.contract_cap, p.kelly * np.maximum(0, edge[eligible]) / (1 - c[eligible])
    )
    wins = buy_yes == d.resolved_yes.to_numpy()
    when = d.forecast_utc.tolist()
    paid = d.label_available_utc.tolist()
    day = d.expiry_date_et.to_numpy()
    cash = START
    locked = 0.0
    exposures = {}
    pending = []
    curve = []
    stakes = np.zeros(len(d))

    def record(t):
        curve.append((t, cash, locked, cash + locked))

    def settle(t):
        nonlocal cash, locked
        while pending and (t is None or pending[0][0] <= t):
            ts = pending[0][0]
            while pending and pending[0][0] == ts:
                _, i = heapq.heappop(pending)
                locked -= stakes[i]
                exposures[day[i]] -= stakes[i]
                cash += stakes[i] / c[i] if wins[i] else 0.0
            record(ts)

    record(when[0] - pd.Timedelta(seconds=1))
    for t, idx in d.groupby("forecast_utc", sort=False).indices.items():
        settle(t)
        equity = cash + locked
        desired = (
            np.where(eligible[idx], min(p.fixed, p.contract_cap * equity), 0.0)
            if p.fixed
            else fraction[idx] * (equity if p.reinvest else START)
        )
        desired = np.minimum(desired, p.contract_cap * equity)
        desired = np.minimum(desired, p.max_shares * c[idx])
        # Pro-rate simultaneous strikes, then enforce the shared cash budget.
        for dt in np.unique(day[idx]):
            mask = day[idx] == dt
            requested = desired[mask].sum()
            if requested > 0:
                room = max(0.0, p.expiry_cap * equity - exposures.get(dt, 0.0))
                desired[mask] *= min(1.0, room / requested)
        total = desired.sum()
        if total > cash and total > 0:
            desired *= max(cash, 0.0) / total
        stakes[idx] = desired
        for i in idx[desired > 0]:
            exposures[day[i]] = exposures.get(day[i], 0.0) + stakes[i]
            heapq.heappush(pending, (paid[i], i))
        # Spending all available cash can leave a floating-point remainder after
        # pro-rating. It cannot finance another trade before the next payout.
        cash = 0.0 if total >= cash else cash - desired.sum()
        locked += desired.sum()
        require(cash >= -1e-7, "borrowed cash")
        record(t)
    settle(None)
    active = stakes > 0
    gain = np.zeros(len(d))
    gain[active] = stakes[active] * (wins[active] / c[active] - 1)
    require(
        abs(locked) < 1e-6 and np.isclose(cash, START + gain.sum()), "ledger does not reconcile"
    )
    path = (
        pd.DataFrame(curve, columns=["utc", "cash", "open_cost", "equity_at_cost"])
        .groupby("utc", sort=True)
        .last()
        .reset_index()
    )
    # Use the daily close so the order of settlements seconds apart cannot drive drawdown.
    daily = path.groupby(path.utc.dt.tz_convert("America/New_York").dt.date).tail(1)
    values = np.r_[START, daily.equity_at_cost]
    drawdown = 1 - values / np.maximum.accumulate(values)
    summary = dict(
        **asdict(p),
        opportunities=len(d),
        trades=int(active.sum()),
        buys_yes=int((active & buy_yes).sum()),
        buys_no=int((active & ~buy_yes).sum()),
        end_equity=cash,
        net_pnl=gain.sum(),
        net_return=cash / START - 1,
        max_drawdown=drawdown.max(),
        total_staked=stakes.sum(),
        pnl_per_dollar=gain.sum() / stakes.sum() if active.any() else np.nan,
        brier=np.mean((q - d.resolved_yes.to_numpy()) ** 2) if p.signal != "cash" else np.nan,
    )
    if not detail:
        return summary, None, None
    ledger = d[
        KEY
        + [
            "expiry_utc",
            "label_available_utc",
            "strike",
            "market_observed_utc",
            "market_age_minutes",
            "resolved_yes",
            "market_yes_probability",
        ]
    ].copy()
    if "safe_spot_time" in d:
        ledger["safe_spot_time"] = d.safe_spot_time
    ledger["predicted_yes"] = q
    ledger["sim_yes_cost"] = m + cost
    ledger["sim_no_cost"] = 1 - m + cost
    ledger["decision"] = np.where(active, np.where(buy_yes, "Yes", "No"), "Skip")
    ledger["stake"] = stakes
    ledger["shares"] = np.divide(stakes, c, out=np.zeros_like(c), where=active)
    ledger["net_pnl"] = gain
    ledger["estimated_edge_selected_side"] = edge
    return summary, ledger, path
