"""Figure 1. Net returns at four assumed bid–ask spreads."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(spread, path):
    panels = [
        (
            1,
            "(a)  One day before settlement",
            (-20, 50),
            [-20, 0, 20, 40],
            [
                ("p_s_logistic_no_market_fixed", "Logistic without price"),
                ("panel_bs_fixed", "Black–Scholes"),
            ],
        ),
        (
            3,
            "(b)  Three days before settlement",
            (-110, 100),
            [-100, -50, 0, 50, 100],
            [("p_s_rf_fixed", "Random forest"), ("p_s_gb_fixed", "Gradient boosting")],
        ),
    ]
    with plt.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7))
        fig.subplots_adjust(top=0.69, bottom=0.23, left=0.08, right=0.985, wspace=0.30)
        for ax, (days, title, limits, ticks, series) in zip(axes, panels):
            ax.set_title(title, fontsize=11, fontweight="bold", pad=28)
            ax.axhline(0, linestyle=":", color="black", linewidth=0.8)
            for i, (key, label) in enumerate(series):
                rows = spread[(spread.horizon_days == days) & (spread.strategy == key)].sort_values(
                    "spread"
                )
                x = 100 * rows.spread.to_numpy()
                y = 100 * rows.net_return.to_numpy()
                ax.plot(
                    x,
                    y,
                    "s--" if i else "o-",
                    lw=1.2,
                    color="black",
                    ms=4,
                    markerfacecolor="white" if i else "black",
                    label=label,
                )
                for width, ret in zip(x, y):
                    if width == 2 and (days == 3 or i == 0):
                        ax.annotate(
                            f"{ret:+.1f}%".replace("-", "−"),
                            (width, ret),
                            xytext=(6, 5),
                            textcoords="offset points",
                            weight="bold",
                        )
                    if days == 1 and i == 0 and width == 4:
                        ax.annotate(
                            f"{ret:+.1f}%".replace("-", "−"),
                            (width, ret),
                            xytext=(14, 12),
                            textcoords="offset points",
                            weight="bold",
                            arrowprops={"arrowstyle": "-", "lw": 0.7},
                        )
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=2,
                frameon=False,
                columnspacing=1.3,
                fontsize=8.6,
                handlelength=2.1,
                borderaxespad=0,
            )
            ax.set(
                xlabel="Full spread (cents per share)",
                ylabel="Net return (%)",
                xlim=(-0.25, 8.25),
                xticks=[0, 2, 4, 8],
                ylim=limits,
                yticks=ticks,
            )
        fig.savefig(path, dpi=225, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
