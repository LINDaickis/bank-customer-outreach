"""Render figures from the result tables. No model retraining.

English titles and axis labels so figures can be dropped into a slide deck.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def fig_feature_value():
    d = pd.read_csv(c.TABLES / "01_feature_value.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    short = {"profile_only": "Profile only",
             "profile_touchpoint": "+ Touchpoint",
             "full": "+ Context (full)",
             "full_logistic": "Full (logistic)"}
    labels = []
    for _, r in d.iterrows():
        k = r["feature_set"]
        labels.append(short.get(k, k) if r["model"] == "catboost" else "Full (logistic)")
    x = np.arange(len(d))
    ax.bar(x - 0.18, d["auc"], width=0.36, label="AUC", color="#2563eb")
    ax.bar(x + 0.18, d["pr_auc"], width=0.36, label="PR-AUC", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Touchpoint features raise predictive value")
    ax.set_ylim(0, 0.9)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig1_feature_value.png", bbox_inches="tight")
    plt.close(fig)


def fig_dependence():
    d = pd.read_csv(c.TABLES / "02_shap_dependence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, feat, title in [(axes[0], "previous", "Past calls (previous)"),
                            (axes[1], "campaign", "Calls this round (campaign)")]:
        s = d[d.feature == feat].copy()
        s["value"] = pd.to_numeric(s["value"], errors="coerce")
        s = s.dropna(subset=["value"]).sort_values("value")
        s = s[s.value <= 10]
        ax.plot(s.value, s.mean_shap, marker="o", color="#2563eb", linewidth=1.8)
        ax.axhline(0, color="#888", linestyle="--", linewidth=0.8)
        if feat == "campaign":
            ax.axvline(4, color="#dc2626", linestyle="--", linewidth=1,
                       label="turning point = 4")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.axvline(4, color="#dc2626", linestyle="--", linewidth=1,
                       label="positive from 4")
            ax.legend(frameon=False, fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Number of calls")
        ax.set_ylabel("Mean SHAP value")
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig2_shap_dependence.png", bbox_inches="tight")
    plt.close(fig)


def fig_segments():
    d = pd.read_csv(c.TABLES / "03_segment_rules.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    order = ["warm", "new", "stop"]
    d = d.set_index("segment").loc[order].reset_index()
    cols = {"warm": "#16a34a", "new": "#2563eb", "stop": "#dc2626"}
    axes[0].bar(d.segment, d.actual_rate * 100, color=[cols[s] for s in d.segment])
    axes[0].axhline(d.actual_rate.mean() * 100, color="#888", linestyle="--", linewidth=0.8)
    axes[0].set_title("Subscription rate by segment")
    axes[0].set_ylabel("Subscription rate (%)")
    axes[1].bar(d.segment, d.share * 100, color=[cols[s] for s in d.segment])
    axes[1].set_title("Share of customers")
    axes[1].set_ylabel("Share (%)")
    for ax in axes:
        for i, v in enumerate(ax.containers[0]):
            ax.text(i, v.get_height() + 0.6, f"{v.get_height():.1f}",
                    ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig3_segments.png", bbox_inches="tight")
    plt.close(fig)


def fig_within_segment():
    d = pd.read_csv(c.TABLES / "03_within_segment_score.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    order = ["warm", "new", "stop"]
    bands = ["Q1_low", "Q2", "Q3", "Q4_high"]
    colours = ["#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8"]
    x = np.arange(len(order))
    w = 0.2
    for i, (band, col) in enumerate(zip(bands, colours)):
        vals = []
        for seg in order:
            s = d[(d.segment == seg) & (d.score_band == band)]
            vals.append(s.actual_rate.iloc[0] * 100 if len(s) else 0)
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=band, color=col)
        for b, v in zip(bars, vals):
            if v > 5:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}",
                        ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Subscription rate (%)")
    ax.set_title("Profile score separates clients inside each segment")
    ax.legend(frameon=False, fontsize=8, title="Model score")
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig4_within_segment.png", bbox_inches="tight")
    plt.close(fig)


def fig_profile_by_stage():
    d = pd.read_csv(c.TABLES / "04_profile_by_stage.csv")
    fields = ["contact", "housing", "age", "job"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    stage_col = {"warm": "#16a34a", "new": "#2563eb", "stop": "#dc2626"}
    for ax, field in zip(axes.flat, fields):
        s = d[d.field == field].copy()
        vals = s.value.unique().tolist()
        stages = ["warm", "new", "stop"]
        x = np.arange(len(vals))
        w = 0.25
        for i, st in enumerate(stages):
            rates = []
            for v in vals:
                row = s[(s.value == v) & (s.stage == st)]
                rates.append(row.subscription_rate.iloc[0] * 100 if len(row) else 0)
            ax.bar(x + (i - 1) * w, rates, width=w, label=st,
                   color=stage_col[st])
        ax.set_xticks(x)
        ax.set_xticklabels(vals, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Subscription rate (%)")
        ax.set_title(f"Subscription rate by {field} and stage")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig5_profile_by_stage.png", bbox_inches="tight")
    plt.close(fig)


def fig_joint_table():
    d = pd.read_csv(c.TABLES / "06_joint_rate_table.csv")
    piv = d.pivot(index="p", columns="c", values="mean") * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=50)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_yticks(range(len(piv.index)))
    ax.set_xticklabels([str(x) for x in piv.columns])
    ax.set_yticklabels([str(x) for x in piv.index])
    ax.set_xlabel("Calls this round (campaign, 6 = 6+)")
    ax.set_ylabel("Past calls (previous, 6 = 6+)")
    ax.set_title("Subscription rate (%) by two call counts (dev)")
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="%", shrink=0.8)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig6_joint_table.png", bbox_inches="tight")
    plt.close(fig)


def fig_rule_comparison():
    d = pd.read_csv(c.TABLES / "06_joint_rule_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    names = ["L2_separate_thresholds", "R1_joint_table", "R2_decision_tree"]
    labels = ["Separate\nthresholds", "Joint\ntable", "Joint\ntree"]
    d = d.set_index("rule").loc[names].reset_index()
    x = np.arange(len(d))
    axes[0].bar(x, d.share * 100, color="#2563eb", width=0.55)
    axes[0].set_title("Customers contacted")
    axes[0].set_ylabel("Share of test set (%)")
    axes[1].bar(x, d.subscription_rate * 100, color="#16a34a", width=0.55)
    axes[1].set_title("Subscription rate among contacted")
    axes[1].set_ylabel("Rate (%)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    for i, v in enumerate(d.share * 100):
        axes[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    for i, v in enumerate(d.subscription_rate * 100):
        axes[1].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig7_rule_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_cold_start():
    d = pd.read_csv(c.TABLES / "07_cold_start_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    names = ["R0_separate_thresholds", "R1_joint_table",
             "R2_two_field_tree", "R3_three_field_tree"]
    labels = ["Separate\nthresholds", "Joint\ntable", "Joint\ntree", "Tree +\nprofile"]
    d = d.set_index("rule").loc[names].reset_index()
    x = np.arange(len(d))
    axes[0].bar(x, d.subscription_rate * 100, color="#2563eb", width=0.6)
    axes[0].set_title("Subscription rate among contacted")
    axes[0].set_ylabel("Rate (%)")
    axes[1].bar(x, d.previous0_contacted, color="#16a34a", width=0.6)
    axes[1].set_title("Cold-start clients (previous=0) reached")
    axes[1].set_ylabel("Clients")
    for ax, vals in [(axes[0], d.subscription_rate * 100),
                     (axes[1], d.previous0_contacted)]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        for i, v in enumerate(vals):
            ax.text(i, v + (0.5 if ax == axes[0] else 20), f"{v:.1f}",
                    ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig8_cold_start.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_feature_value()
    fig_dependence()
    fig_segments()
    fig_within_segment()
    fig_profile_by_stage()
    fig_joint_table()
    fig_rule_comparison()
    fig_cold_start()
    print("Figures saved to", c.FIGS)
