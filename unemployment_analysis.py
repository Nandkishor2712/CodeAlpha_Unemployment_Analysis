"""
CodeAlpha Data Science Internship - Task 2: Unemployment Analysis with Python
===========================================================================
Cleans, explores, and visualizes India's monthly unemployment data (May 2019 - Jun 2020),
quantifies the Covid-19 lockdown shock, evaluates seasonal/regional patterns,
and derives actionable economic and social policy insights.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

COVID_START = pd.Timestamp("2020-03-01")
LOCKDOWN_PEAK_START = pd.Timestamp("2020-04-01")
LOCKDOWN_PEAK_END = pd.Timestamp("2020-05-31")


def resolve_dataset_path() -> Path:
    """Locate 'Unemployment in India.csv' in the script directory or parent workspace."""
    candidates = [
        Path(__file__).resolve().parent / "Unemployment in India.csv",
        Path(__file__).resolve().parent.parent / "Unemployment in India.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find 'Unemployment in India.csv' in the script directory or its parent directory."
    )


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV, remove blank rows, strip whitespace, parse dates, and engineer time/period features."""
    raw_df = pd.read_csv(csv_path)
    raw_rows = int(len(raw_df))

    df = raw_df.dropna(how="all").copy()
    blank_rows_removed = raw_rows - int(len(df))

    # Standardize column names and string values (raw CSV contains leading whitespace)
    df.columns = df.columns.str.strip()
    for col in ["Region", "Date", "Frequency", "Area"]:
        df[col] = df[col].astype(str).str.strip()

    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        df = df.drop_duplicates().copy()

    # Short standardized column aliases for convenience alongside full names
    df = df.rename(
        columns={
            "Estimated Unemployment Rate (%)": "Unemployment_Rate",
            "Estimated Employed": "Employed",
            "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
        }
    )

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    df["Period"] = np.where(df["Date"] < COVID_START, "Pre-Covid (May 2019-Feb 2020)", "Covid-19 (Mar-Jun 2020)")

    def classify_phase(dt: pd.Timestamp) -> str:
        if dt < COVID_START:
            return "Pre-Covid"
        if LOCKDOWN_PEAK_START <= dt <= LOCKDOWN_PEAK_END:
            return "Lockdown Peak (Apr-May 2020)"
        if dt.month == 3 and dt.year == 2020:
            return "Lockdown Onset (Mar 2020)"
        return "Early Reopening (Jun 2020)"

    df["Covid_Phase"] = df["Date"].apply(classify_phase)
    df = df.sort_values(["Date", "Area", "Region"]).reset_index(drop=True)

    cleaning_summary = {
        "raw_rows": raw_rows,
        "blank_rows_removed": blank_rows_removed,
        "duplicate_rows_removed": duplicate_rows,
        "clean_rows": int(len(df)),
        "missing_after_cleaning": {k: int(v) for k, v in df.isna().sum().to_dict().items()},
        "date_range": {
            "start": df["Date"].min().strftime("%Y-%m-%d"),
            "end": df["Date"].max().strftime("%Y-%m-%d"),
            "unique_months": int(df["YearMonth"].nunique()),
        },
        "regions_count": int(df["Region"].nunique()),
        "area_counts": {str(k): int(v) for k, v in df["Area"].value_counts().items()},
    }
    return df, cleaning_summary


def compute_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute monthly, area-period, and state-level Covid-19 shock metrics and statistical tests."""
    monthly = (
        df.groupby(["Date", "YearMonth", "Period"], as_index=False)
        .agg(
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Median_Unemployment_Rate=("Unemployment_Rate", "median"),
            Mean_LPR=("Labour_Participation_Rate", "mean"),
            Total_Employed=("Employed", "sum"),
            Mean_Employed=("Employed", "mean"),
            Records=("Region", "count"),
        )
        .sort_values("Date")
    )

    area_period = (
        df.groupby(["Area", "Period"], as_index=False)
        .agg(
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Median_Unemployment_Rate=("Unemployment_Rate", "median"),
            Max_Unemployment_Rate=("Unemployment_Rate", "max"),
            Mean_LPR=("Labour_Participation_Rate", "mean"),
            Mean_Employed=("Employed", "mean"),
            Records=("Region", "count"),
        )
    )

    # State-level comparison: Pre-Covid vs Lockdown Peak (Apr-May 2020) vs Early Reopening (Jun 2020)
    pre = (
        df[df["Period"] == "Pre-Covid (May 2019-Feb 2020)"]
        .groupby("Region", as_index=False)
        .agg(
            PreCovid_Unemp=("Unemployment_Rate", "mean"),
            PreCovid_LPR=("Labour_Participation_Rate", "mean"),
        )
    )
    peak = (
        df[df["Covid_Phase"] == "Lockdown Peak (Apr-May 2020)"]
        .groupby("Region", as_index=False)
        .agg(
            Lockdown_Peak_Unemp=("Unemployment_Rate", "mean"),
            Lockdown_Max_Unemp=("Unemployment_Rate", "max"),
            Lockdown_Peak_LPR=("Labour_Participation_Rate", "mean"),
        )
    )
    reopen = (
        df[df["Covid_Phase"] == "Early Reopening (Jun 2020)"]
        .groupby("Region", as_index=False)
        .agg(
            June2020_Unemp=("Unemployment_Rate", "mean"),
            June2020_LPR=("Labour_Participation_Rate", "mean"),
        )
    )

    state_impact = pre.merge(peak, on="Region", how="outer").merge(reopen, on="Region", how="outer")
    state_impact["Unemp_Surge_pp"] = state_impact["Lockdown_Peak_Unemp"] - state_impact["PreCovid_Unemp"]
    state_impact["LPR_Change_pp"] = state_impact["Lockdown_Peak_LPR"] - state_impact["PreCovid_LPR"]
    state_impact = state_impact.sort_values("Unemp_Surge_pp", ascending=False).reset_index(drop=True)

    # Statistical tests: Pre-Covid vs Covid-19 period (all observations & Apr-May peak)
    pre_vals = df.loc[df["Period"] == "Pre-Covid (May 2019-Feb 2020)", "Unemployment_Rate"]
    covid_vals = df.loc[df["Period"] == "Covid-19 (Mar-Jun 2020)", "Unemployment_Rate"]
    peak_vals = df.loc[df["Covid_Phase"] == "Lockdown Peak (Apr-May 2020)", "Unemployment_Rate"]

    t_stat_covid, p_val_covid = stats.ttest_ind(covid_vals, pre_vals, equal_var=False)
    u_stat_covid, u_pval_covid = stats.mannwhitneyu(covid_vals, pre_vals, alternative="greater")

    pre_lpr = df.loc[df["Period"] == "Pre-Covid (May 2019-Feb 2020)", "Labour_Participation_Rate"]
    peak_lpr = df.loc[df["Covid_Phase"] == "Lockdown Peak (Apr-May 2020)", "Labour_Participation_Rate"]
    t_stat_lpr, p_val_lpr = stats.ttest_ind(peak_lpr, pre_lpr, equal_var=False)

    # Year-over-Year seasonal comparison for overlapping months (May & June 2019 vs 2020)
    yoy = (
        df[df["Month"].isin([5, 6])]
        .groupby(["Year", "Month_Name"], as_index=False)
        .agg(
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Mean_LPR=("Labour_Participation_Rate", "mean"),
            Total_Employed=("Employed", "sum"),
        )
    )

    # Pre-Covid seasonal pattern by month
    precovid_seasonal = (
        df[df["Period"] == "Pre-Covid (May 2019-Feb 2020)"]
        .groupby(["Month", "Month_Name", "Area"], as_index=False)["Unemployment_Rate"]
        .mean()
        .sort_values(["Month", "Area"])
    )

    stats_summary = {
        "overall_mean_unemployment_rate": round(float(df["Unemployment_Rate"].mean()), 2),
        "precovid_mean_unemployment_rate": round(float(pre_vals.mean()), 2),
        "covid_period_mean_unemployment_rate": round(float(covid_vals.mean()), 2),
        "lockdown_peak_mean_unemployment_rate": round(float(peak_vals.mean()), 2),
        "welch_t_test_covid_vs_precovid_unemp": {
            "t_statistic": round(float(t_stat_covid), 4),
            "p_value": float(p_val_covid),
        },
        "mann_whitney_covid_vs_precovid_unemp": {
            "u_statistic": round(float(u_stat_covid), 2),
            "p_value": float(u_pval_covid),
        },
        "precovid_mean_lpr": round(float(pre_lpr.mean()), 2),
        "lockdown_peak_mean_lpr": round(float(peak_lpr.mean()), 2),
        "welch_t_test_peak_vs_precovid_lpr": {
            "t_statistic": round(float(t_stat_lpr), 4),
            "p_value": float(p_val_lpr),
        },
        "yoy_may_june_comparison": yoy.round(2).to_dict(orient="records"),
        "precovid_seasonal_by_area": precovid_seasonal.round(2).to_dict(orient="records"),
    }
    return monthly, area_period, state_impact, stats_summary


def generate_visualizations(
    df: pd.DataFrame,
    monthly: pd.DataFrame,
    state_impact: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create 5 analytical charts covering trends, Rural/Urban divide, state shocks, and seasonality."""
    sns.set_theme(style="whitegrid")

    # 1. National Monthly Unemployment Rate & Labour Participation Rate Trend
    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    ax1.axvspan(
        pd.Timestamp("2020-03-15"),
        pd.Timestamp("2020-06-05"),
        color="#e76f51",
        alpha=0.12,
        label="Covid-19 Lockdown Window",
    )
    l1 = ax1.plot(
        monthly["Date"],
        monthly["Mean_Unemployment_Rate"],
        marker="o",
        linewidth=2.5,
        color="#d62828",
        label="Mean Unemployment Rate (%)",
    )
    ax1.set_ylabel("Mean Unemployment Rate (%)", color="#d62828", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#d62828")
    ax1.set_ylim(0, max(monthly["Mean_Unemployment_Rate"]) + 5)

    ax2 = ax1.twinx()
    l2 = ax2.plot(
        monthly["Date"],
        monthly["Mean_LPR"],
        marker="s",
        linestyle="--",
        linewidth=2.2,
        color="#1d3557",
        label="Mean Labour Participation Rate (%)",
    )
    ax2.set_ylabel("Mean Labour Participation Rate (%)", color="#1d3557", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#1d3557")
    ax2.set_ylim(25, 52)
    ax2.grid(False)

    # Annotate April and May 2020 peaks
    for _, row in monthly[monthly["YearMonth"].isin(["2020-04", "2020-05"])].iterrows():
        ax1.annotate(
            f"{row['Mean_Unemployment_Rate']:.1f}%",
            xy=(row["Date"], row["Mean_Unemployment_Rate"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#9b2226",
        )

    ax1.set_xticks(monthly["Date"])
    ax1.set_xticklabels(monthly["Date"].dt.strftime("%b %Y"), rotation=35, ha="right")
    ax1.set_title(
        "India Monthly Unemployment Rate & Labour Participation Rate (May 2019 - Jun 2020)",
        fontsize=13,
        fontweight="bold",
    )
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "01_national_unemployment_and_lpr_trend.png", dpi=200)
    plt.close(fig)

    # 2. Rural vs Urban Monthly Trend + Period Boxplot
    area_monthly = (
        df.groupby(["Date", "Area"], as_index=False)["Unemployment_Rate"]
        .mean()
        .sort_values("Date")
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    sns.lineplot(
        data=area_monthly,
        x="Date",
        y="Unemployment_Rate",
        hue="Area",
        style="Area",
        markers=True,
        dashes=False,
        linewidth=2.3,
        palette={"Urban": "#e63946", "Rural": "#2a9d8f"},
        ax=axes[0],
    )
    axes[0].axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-05"), color="#f4a261", alpha=0.15)
    axes[0].set_title("Monthly Unemployment Rate: Rural vs Urban", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Mean Unemployment Rate (%)")
    axes[0].set_xticks(monthly["Date"])
    axes[0].set_xticklabels(monthly["Date"].dt.strftime("%b %y"), rotation=35, ha="right")

    sns.boxplot(
        data=df,
        x="Period",
        y="Unemployment_Rate",
        hue="Area",
        palette={"Urban": "#e63946", "Rural": "#2a9d8f"},
        ax=axes[1],
    )
    axes[1].set_title("Distribution Shift: Pre-Covid vs Covid-19", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Unemployment Rate (%)")
    axes[1].tick_params(axis="x", rotation=8)
    fig.tight_layout()
    fig.savefig(output_dir / "02_rural_vs_urban_covid_impact.png", dpi=200)
    plt.close(fig)

    # 3. State-wise Pre-Covid vs Lockdown Peak Comparison (Top 15 hardest-hit by surge)
    top_surge = state_impact.dropna(subset=["Lockdown_Peak_Unemp"]).head(15).sort_values("Unemp_Surge_pp")
    fig, ax = plt.subplots(figsize=(11, 7))
    y_pos = np.arange(len(top_surge))
    ax.hlines(
        y=y_pos,
        xmin=top_surge["PreCovid_Unemp"],
        xmax=top_surge["Lockdown_Peak_Unemp"],
        color="#6c757d",
        linewidth=2.2,
        alpha=0.75,
    )
    ax.scatter(
        top_surge["PreCovid_Unemp"],
        y_pos,
        color="#457b9d",
        s=75,
        label="Pre-Covid Mean (May 2019-Feb 2020)",
        zorder=3,
    )
    ax.scatter(
        top_surge["Lockdown_Peak_Unemp"],
        y_pos,
        color="#d62828",
        s=85,
        label="Lockdown Peak Mean (Apr-May 2020)",
        zorder=3,
    )
    for idx, (_, row) in enumerate(top_surge.iterrows()):
        ax.text(
            row["Lockdown_Peak_Unemp"] + 0.8,
            idx,
            f"+{row['Unemp_Surge_pp']:.1f} pp",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#9b2226",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_surge["Region"])
    ax.set_xlabel("Unemployment Rate (%)")
    ax.set_xlim(0, top_surge["Lockdown_Peak_Unemp"].max() + 10)
    ax.set_title(
        "Top 15 Regions by Covid-19 Lockdown Unemployment Surge (Percentage Points)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "03_statewise_covid_shock.png", dpi=200)
    plt.close(fig)

    # 4. State x Month Heatmap (All 28 Regions)
    pivot_heat = (
        df.pivot_table(
            index="Region",
            columns="YearMonth",
            values="Unemployment_Rate",
            aggfunc="mean",
        )
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        pivot_heat,
        cmap="YlOrRd",
        annot=True,
        fmt=".1f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        cbar_kws={"label": "Mean Unemployment Rate (%)"},
        ax=ax,
    )
    ax.set_title("Monthly Unemployment Rate (%) Across All 28 Indian States/UTs", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("State / UT")
    fig.tight_layout()
    fig.savefig(output_dir / "04_state_month_heatmap.png", dpi=200)
    plt.close(fig)

    # 5. Seasonal Pre-Covid Pattern & Year-over-Year May/June Comparison + LPR Relationship
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    yoy_df = df[df["Month"].isin([5, 6])].copy()
    sns.barplot(
        data=yoy_df,
        x="Month_Name",
        y="Unemployment_Rate",
        hue="Year",
        palette={2019: "#457b9d", 2020: "#e63946"},
        errorbar=None,
        ax=axes[0],
    )
    axes[0].set_ylim(0, 29)
    axes[0].set_title("Year-over-Year Seasonal vs Covid Shock (May & June)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Mean Unemployment Rate (%)")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9, fontweight="bold")

    sns.scatterplot(
        data=df,
        x="Labour_Participation_Rate",
        y="Unemployment_Rate",
        hue="Covid_Phase",
        style="Area",
        alpha=0.75,
        s=55,
        ax=axes[1],
    )
    axes[1].set_title("Unemployment Rate vs Labour Participation Rate by Phase", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Estimated Labour Participation Rate (%)")
    axes[1].set_ylabel("Estimated Unemployment Rate (%)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "05_seasonal_yoy_and_lpr_relationship.png", dpi=200)
    plt.close(fig)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = resolve_dataset_path()
    df, cleaning_summary = load_and_clean_data(dataset_path)
    monthly, area_period, state_impact, stats_summary = compute_summary_tables(df)
    generate_visualizations(df, monthly, state_impact, output_dir)

    # Save cleaned dataset and analytical tables
    df.to_csv(output_dir / "cleaned_unemployment_india.csv", index=False)
    monthly.to_csv(output_dir / "monthly_summary.csv", index=False)
    area_period.to_csv(output_dir / "area_period_summary.csv", index=False)
    state_impact.round(2).to_csv(output_dir / "state_covid_impact.csv", index=False)

    top_5_surge = state_impact.dropna(subset=["Unemp_Surge_pp"]).head(5)[
        ["Region", "PreCovid_Unemp", "Lockdown_Peak_Unemp", "Unemp_Surge_pp", "June2020_Unemp"]
    ].round(2).to_dict(orient="records")

    top_5_precovid = state_impact.sort_values("PreCovid_Unemp", ascending=False).head(5)[
        ["Region", "PreCovid_Unemp", "Lockdown_Peak_Unemp", "June2020_Unemp"]
    ].round(2).to_dict(orient="records")

    summary_payload = {
        "cleaning": cleaning_summary,
        "statistics": stats_summary,
        "area_period_summary": area_period.round(2).to_dict(orient="records"),
        "top_5_lockdown_surge_regions": top_5_surge,
        "top_5_chronic_precovid_unemployment_regions": top_5_precovid,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("=== Unemployment Dataset Cleaning Summary ===")
    print(json.dumps(cleaning_summary, indent=2))
    print("\n=== Area x Period Summary ===")
    print(area_period.round(2).to_string(index=False))
    print("\n=== Top 10 Regions by Lockdown Unemployment Surge (pp) ===")
    print(
        state_impact.dropna(subset=["Unemp_Surge_pp"])
        .head(10)[["Region", "PreCovid_Unemp", "Lockdown_Peak_Unemp", "Unemp_Surge_pp", "LPR_Change_pp", "June2020_Unemp"]]
        .round(2)
        .to_string(index=False)
    )
    print("\n=== Key Statistical Tests ===")
    print(f"Pre-Covid mean unemployment: {stats_summary['precovid_mean_unemployment_rate']}%")
    print(f"Lockdown Peak (Apr-May 2020) mean unemployment: {stats_summary['lockdown_peak_mean_unemployment_rate']}%")
    print(f"Welch t-test (Covid vs Pre-Covid): t={stats_summary['welch_t_test_covid_vs_precovid_unemp']['t_statistic']}, p={stats_summary['welch_t_test_covid_vs_precovid_unemp']['p_value']:.3e}")
    print(f"Pre-Covid mean LPR: {stats_summary['precovid_mean_lpr']}% -> Lockdown Peak LPR: {stats_summary['lockdown_peak_mean_lpr']}%")
    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
