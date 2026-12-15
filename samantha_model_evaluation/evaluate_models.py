"""IEOR 242A — model evaluation for the Polymarket BTC threshold project.

Reads ../data/btc_model_panel.csv, and for each horizon (1, 3, 6 days):
  1. trains the models on `train`, picks settings on `validation`, scores on `test`
  2. reports Brier / log loss, overall and for contracts priced 10–90%
  3. draws calibration plots and the "Yes overpricing vs BTC move" chart
  4. saves every validation and test prediction for the decision analysis

Usage:  python evaluate_models.py
Outputs go to ./outputs/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
EPS = 1e-6
HORIZONS = (1, 3, 6)

MARKET, BS, BSG = "market_yes_probability", "bs_r_zero_probability", "bs_garch_r_zero_probability"
SPOT = ["log_moneyness", "btc_log_return_1d", "btc_log_return_3d", "btc_log_return_7d",
        "realized_vol_30d_ann", "garch_vol_ann"]

# Chart styling (reference palette, light mode; 3 series max per chart)
C_MARKET, C_BS, C_MODEL = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


# ---------- scoring ----------
def brier(y, p):
    return float(np.mean((p - y) ** 2))


def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def block_bootstrap_ci(dates, loss_diff, block=7, reps=4000, seed=242):
    """95% CI for mean(market loss − model loss), resampling blocks of consecutive expiry dates."""
    g = pd.Series(loss_diff).groupby(dates).agg(["sum", "count"])
    sums, sizes, n = g["sum"].to_numpy(), g["count"].to_numpy(), len(g)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, (reps, int(np.ceil(n / block))))
    idx = (starts[..., None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    return np.quantile(means, [0.025, 0.975])


# ---------- models ----------
def features(df):
    lo = df[[MARKET, BS, BSG]].clip(EPS, 1 - EPS).apply(logit)
    lo.columns = ["logit_market", "logit_bs", "logit_bsg"]
    return {
        # "independent": BTC data + theory only, never sees the market price
        "logistic_no_market": pd.concat([df[SPOT], lo[["logit_bs", "logit_bsg"]]], axis=1).to_numpy(),
        # "market-adjusted": same plus the market price
        "logistic_with_market": pd.concat([df[SPOT], lo], axis=1).to_numpy(),
        "random_forest": df[[MARKET, BS, BSG] + SPOT].to_numpy(),
        "gradient_boosting": df[[MARKET, BS, BSG] + SPOT].to_numpy(),
    }


def candidates(name):
    if name.startswith("logistic"):
        return [(f"C={c}", make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)))
                for c in (0.01, 0.1, 1.0, 10.0)]
    if name == "random_forest":
        return [(f"min_leaf={m}", RandomForestClassifier(n_estimators=400, min_samples_leaf=m,
                                                          max_features="sqrt", n_jobs=-1, random_state=242))
                for m in (20, 50, 100)]
    return [(f"leaves={l},iters={i}", HistGradientBoostingClassifier(
                max_leaf_nodes=l, max_iter=i, min_samples_leaf=40, learning_rate=0.05,
                l2_regularization=1.0, early_stopping=False, random_state=242))
            for l in (5, 11) for i in (60, 120)]


def fit_select(name, X, y, tr, va):
    best = None
    for label, model in candidates(name):
        model.fit(X[tr], y[tr])
        score = brier(y[va], model.predict_proba(X[va])[:, 1])
        if best is None or score < best[0]:
            best = (score, label, model)
    return best


# ---------- main evaluation ----------
def evaluate(d):
    rows, preds = [], []
    for h in HORIZONS:
        df = d[d.horizon_days == h].reset_index(drop=True)
        y = df.resolved_yes.to_numpy()
        tr, va, te = (df.split == "train").to_numpy(), (df.split == "validation").to_numpy(), (df.split == "test").to_numpy()
        p = {"market": df[MARKET].to_numpy(), "black_scholes": df[BS].to_numpy(),
             "black_scholes_garch": df[BSG].to_numpy()}
        chosen = {}
        for name, X in features(df).items():
            _, label, model = fit_select(name, X, y, tr, va)
            p[name] = model.predict_proba(X)[:, 1]
            chosen[name] = label

        yt, mid = y[te], df.loc[te, MARKET].between(0.1, 0.9).to_numpy()
        dates = df.loc[te, "expiry_date_et"].to_numpy()
        mkt_loss = (p["market"][te] - yt) ** 2
        for name, prob in p.items():
            pt = prob[te]
            lo, hi = block_bootstrap_ci(dates, mkt_loss - (pt - yt) ** 2)
            rows.append({
                "horizon_days": h, "model": name, "settings": chosen.get(name, "—"),
                "brier": brier(yt, pt), "log_loss": logloss(yt, pt),
                "brier_skill_vs_market": 1 - brier(yt, pt) / brier(yt, p["market"][te]),
                "skill_ci95_low": lo / mkt_loss.mean(), "skill_ci95_high": hi / mkt_loss.mean(),
                "brier_10to90": brier(yt[mid], pt[mid]),
                "skill_10to90_vs_market": 1 - brier(yt[mid], pt[mid]) / brier(yt[mid], p["market"][te][mid]),
                "test_rows": int(te.sum()), "test_rows_10to90": int(mid.sum()),
            })
        keep = te | va
        out = df.loc[keep, ["market_id", "expiry_utc", "expiry_date_et", "horizon_days", "split",
                            "strike", "btc_spot_usdt", "resolved_yes"]].copy()
        for name, prob in p.items():
            out[f"p_{name}"] = prob[keep]
        preds.append(out)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


# ---------- charts ----------
def calib_points(p, y, edges):
    b = pd.cut(p, edges, include_lowest=True)
    g = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return g[g.n >= 15]


def chart_market_calibration(d):
    edges = [0, .05, .1, .2, .35, .5, .65, .8, .9, .95, 1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        x = d[d.horizon_days == h]
        g = calib_points(x[MARKET].to_numpy(), x.resolved_yes.to_numpy(), edges)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfectly calibrated")
        ax.plot(g.p, g.y, color=C_MARKET, lw=2, marker="o", ms=7, mec="white", mew=2, label="Market price")
        ax.set_title(f"{h} day{'s' if h > 1 else ''} before expiry", color=INK, loc="left")
        ax.set_xlabel("Market-implied probability of Yes")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    axes[0].set_ylabel("Share that actually resolved Yes")
    axes[0].legend(loc="upper left")
    fig.suptitle("Market prices are close to calibrated; mid-range Yes contracts resolve Yes a bit less often than priced",
                 color=INK, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.01, f"All {len(d):,} contract-horizon rows, Mar 2024 – Dec 2026. Points below the dashed line = Yes overpriced.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(OUT / "1_market_calibration.png", dpi=200)
    plt.close(fig)


def chart_test_calibration(preds):
    edges = [0, .1, .3, .5, .7, .9, 1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    series = [("p_market", "Market price", C_MARKET), ("p_black_scholes_garch", "Black–Scholes (GARCH vol)", C_BS),
              ("p_logistic_with_market", "Logistic (market + BTC)", C_MODEL)]
    for ax, h in zip(axes, HORIZONS):
        x = preds[preds.horizon_days == h]
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        for col, label, color in series:
            g = calib_points(x[col].to_numpy(), x.resolved_yes.to_numpy(), edges)
            ax.plot(g.p, g.y, color=color, lw=2, marker="o", ms=7, mec="white", mew=2, label=label)
        ax.set_title(f"{h} day{'s' if h > 1 else ''} before expiry", color=INK, loc="left")
        ax.set_xlabel("Predicted probability of Yes")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    axes[0].set_ylabel("Share that actually resolved Yes")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Test set (Sep–Dec 2026): at 3 and 6 days the logistic model sits closer to the diagonal than the market",
                 color=INK, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.01, "Test set: 891 contracts across 81 expiry dates (13 Sep – 2 Dec 2026). Bins with < 15 contracts omitted.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(OUT / "2_test_calibration_by_model.png", dpi=200)
    plt.close(fig)


def monthly_direction(d, h=6, min_rows=100):
    x = d[d.horizon_days == h].copy()
    x["month"] = x.expiry_date_et.str[:7]
    x["overpricing"] = x[MARKET] - x.resolved_yes
    s1 = d[d.horizon_days == 1].groupby("expiry_date_et").btc_spot_usdt.first()
    s6 = d[d.horizon_days == 6].groupby("expiry_date_et").btc_spot_usdt.first()
    x = x.join(np.log(s1 / s6).rename("btc_move"), on="expiry_date_et")
    g = x.groupby("month").agg(rows=("overpricing", "size"), overpricing=("overpricing", "mean"),
                               btc_move=("btc_move", "mean"))
    return g[g.rows >= min_rows]


def chart_direction(d):
    g = monthly_direction(d)
    r = g.overpricing.corr(g.btc_move)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(0, color=INK2, lw=1); ax.axvline(0, color=INK2, lw=1)
    ax.scatter(g.btc_move * 100, g.overpricing, s=70, color=C_MARKET, edgecolor="white", linewidth=2, zorder=3)
    placed = []
    for month, row in g.sort_values("overpricing", ascending=False).iterrows():
        if abs(row.overpricing) > 0.08 or abs(row.btc_move) > 0.03:
            pt = (row.btc_move * 100, row.overpricing)
            near = any(abs(pt[0] - q[0]) < 0.6 and abs(pt[1] - q[1]) < 0.02 for q in placed)
            ax.annotate(month, pt, xytext=(6, -12) if near else (6, 4),
                        textcoords="offset points", color=INK2, fontsize=8.5)
            placed.append(pt)
    ax.set_xlabel("Average BTC move from 6 days to 1 day before expiry (%)")
    ax.set_ylabel("Average (market Yes price − outcome)\nabove 0 = Yes overpriced")
    ax.set_title(f"Yes looks overpriced mainly in months when BTC fell (correlation {r:.2f})",
                 color=INK, loc="left", fontsize=11)
    fig.text(0.01, 0.01, f"6-day horizon; one dot per month with ≥ 100 contracts ({len(g)} months, Sep 2025 – Nov 2026).",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "3_overpricing_vs_btc_move.png", dpi=200)
    plt.close(fig)
    g.to_csv(OUT / "monthly_overpricing_vs_btc.csv")
    return r


def main():
    d = pd.read_csv(DATA / "btc_model_panel.csv", dtype={"market_id": str})
    results, preds = evaluate(d)
    results.to_csv(OUT / "model_scores.csv", index=False)
    preds.to_csv(OUT / "validation_test_predictions.csv", index=False)
    test_preds = preds[preds.split == "test"].drop(columns="split")
    test_preds.to_csv(OUT / "test_predictions.csv", index=False)
    chart_market_calibration(d)
    chart_test_calibration(test_preds)
    r = chart_direction(d)

    show = results[["horizon_days", "model", "brier", "brier_skill_vs_market", "skill_ci95_low",
                    "skill_ci95_high", "skill_10to90_vs_market"]].copy()
    for c in ["brier_skill_vs_market", "skill_ci95_low", "skill_ci95_high", "skill_10to90_vs_market"]:
        show[c] = (show[c] * 100).map("{:+.1f}%".format)
    show["brier"] = show["brier"].map("{:.4f}".format)
    pd.set_option("display.width", 160)
    print(show.to_string(index=False))
    print(f"\nCorrelation between monthly Yes overpricing and BTC move (6-day): {r:.2f}")
    print(f"Saved results, predictions and charts to {OUT}")


if __name__ == "__main__":
    main()
