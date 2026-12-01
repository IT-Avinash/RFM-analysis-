"""
RFM (Recency, Frequency, Monetary) and Cohort Analysis System
==============================================================

Segments customers with RFM scoring and measures retention with monthly
cohort analysis.

Pipeline
--------
1. Load data
2. Clean data (missing IDs, cancellations, duplicates, bad prices/quantities)
3. Feature engineering (TotalPrice, InvoiceMonth, etc.)
4. Exploratory Data Analysis (EDA) with charts
5. RFM metrics -> quintile scores (1-5) -> named segments
6. Cohort analysis -> cohort sizes, retention table, heatmap, curves
7. Save all tables (CSV) and charts (PNG) to the output folder
8. Print key business insights

Usage
-----
    python rfm_cohort_analysis.py
    python rfm_cohort_analysis.py --data online_retail_sample.csv --out results

Expected columns:
    InvoiceNo, StockCode, Description, Quantity, UnitPrice,
    InvoiceDate, CustomerID, Country
(This is the same schema as the public UCI "Online Retail" dataset, so that
file also works. For the Excel version, convert to CSV first.)

Requirements: pandas, numpy, matplotlib, seaborn
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "UnitPrice", "InvoiceDate", "CustomerID", "Country",
]


# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Read the CSV and verify that the required columns exist."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df


# --------------------------------------------------------------------------
# 2. CLEAN
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame):
    """
    Clean the raw transactions and return (clean_df, log_dict).

    Steps (each logged so the report can quote exact numbers):
      a. drop rows with an unparseable InvoiceDate
      b. drop rows with a missing CustomerID (RFM needs a customer identity)
      c. drop cancelled invoices (InvoiceNo starting with 'C')
      d. drop rows with non-positive Quantity or UnitPrice
      e. drop exact duplicate rows
      f. fill missing Description with 'UNKNOWN' (not used by RFM)
      g. fix data types (CustomerID -> int, InvoiceNo -> str)
    """
    log = {"raw_rows": len(df)}

    df = df.dropna(subset=["InvoiceDate"])
    log["after_drop_bad_dates"] = len(df)

    df = df.dropna(subset=["CustomerID"])
    log["after_drop_missing_customer"] = len(df)

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")]
    log["after_drop_cancellations"] = len(df)

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log["after_drop_nonpositive_qty_price"] = len(df)

    df = df.drop_duplicates()
    log["after_drop_duplicates"] = len(df)

    df["Description"] = df["Description"].fillna("UNKNOWN")
    df["CustomerID"] = df["CustomerID"].astype(int)

    df = df.reset_index(drop=True)
    log["clean_rows"] = len(df)
    return df, log


# --------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add revenue and calendar features used by EDA, RFM and cohorts."""
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    df["Weekday"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour
    return df


# --------------------------------------------------------------------------
# 4. EDA
# --------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, out: str) -> dict:
    """Create EDA charts and return a few headline numbers."""
    # Monthly revenue and orders
    monthly = df.groupby("InvoiceMonth").agg(
        Revenue=("TotalPrice", "sum"),
        Orders=("InvoiceNo", "nunique"),
        Customers=("CustomerID", "nunique"),
    )
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].plot(monthly.index.astype(str), monthly["Revenue"], marker="o", color="#1f77b4")
    ax[0].set_title("Monthly Revenue")
    ax[0].set_ylabel("Revenue")
    ax[0].tick_params(axis="x", rotation=45)
    ax[1].bar(monthly.index.astype(str), monthly["Customers"], color="#2ca02c")
    ax[1].set_title("Active Customers per Month")
    ax[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "eda_monthly_trends.png"), dpi=150)
    plt.close()

    # Orders by weekday and hour
    orders = df.drop_duplicates("InvoiceNo")
    order_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.countplot(data=orders, x="Weekday", order=order_days, color="#ff7f0e", ax=ax[0])
    ax[0].set_title("Orders by Weekday")
    ax[0].tick_params(axis="x", rotation=45)
    sns.countplot(data=orders, x="Hour", color="#9467bd", ax=ax[1])
    ax[1].set_title("Orders by Hour of Day")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "eda_weekday_hour.png"), dpi=150)
    plt.close()

    # Top products and countries
    top_products = df.groupby("Description")["TotalPrice"].sum().nlargest(10)
    top_countries = df.groupby("Country")["TotalPrice"].sum().nlargest(8)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    top_products.sort_values().plot.barh(ax=ax[0], color="#17becf")
    ax[0].set_title("Top 10 Products by Revenue")
    top_countries.sort_values().plot.barh(ax=ax[1], color="#d62728")
    ax[1].set_title("Top Countries by Revenue")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "eda_top_products_countries.png"), dpi=150)
    plt.close()

    # Basket-level distribution
    basket = df.groupby("InvoiceNo")["TotalPrice"].sum()
    plt.figure(figsize=(8, 4.5))
    sns.histplot(basket[basket < basket.quantile(0.99)], bins=40, color="#8c564b")
    plt.title("Order Value Distribution (below 99th percentile)")
    plt.xlabel("Order value")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "eda_order_value_distribution.png"), dpi=150)
    plt.close()

    return {
        "total_revenue": df["TotalPrice"].sum(),
        "total_orders": df["InvoiceNo"].nunique(),
        "total_customers": df["CustomerID"].nunique(),
        "avg_order_value": basket.mean(),
        "peak_month": str(monthly["Revenue"].idxmax()),
        "top_country": top_countries.index[0],
    }


# --------------------------------------------------------------------------
# 5. RFM
# --------------------------------------------------------------------------
def segment_customer(row) -> str:
    """
    Map R and F scores (1-5) to a named segment. Rules are evaluated in
    order, and every (R, F) combination falls into exactly one segment.
    """
    r, f = row["R_Score"], row["F_Score"]
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 4:
        return "Loyal Customers"
    if r <= 2 and f >= 4:
        return "Can't Lose Them"
    if r <= 2 and f == 3:
        return "At Risk"
    if r >= 4 and f == 1:
        return "New Customers"
    if r >= 4:
        return "Potential Loyalists"
    if r == 3:
        return "Needs Attention"
    return "Hibernating"  # r <= 2 and f <= 2


def compute_rfm(df: pd.DataFrame):
    """
    Compute Recency, Frequency, Monetary per customer, score them 1-5, and
    assign a segment.

    Recency   = days between the snapshot date and the customer's last order
                (snapshot = last transaction date + 1 day). Lower is better.
    Frequency = number of unique invoices. Higher is better.
    Monetary  = total spend. Higher is better.

    Scoring uses quintiles (pd.qcut). Recency labels are reversed so that 5
    always means "best". Frequency is ranked first (method='first') so that
    many tied values (e.g. lots of one-time buyers) do not break the bins.
    """
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    )

    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    rfm["RFM_Score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    rfm["RFM_Total"] = rfm[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    rfm["Segment"] = rfm.apply(segment_customer, axis=1)
    return rfm, snapshot_date


def summarize_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Profile each segment: size, share, average R/F/M and revenue share."""
    seg = rfm.groupby("Segment").agg(
        Customers=("Recency", "size"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum"),
    )
    seg["Customer_%"] = 100 * seg["Customers"] / seg["Customers"].sum()
    seg["Revenue_%"] = 100 * seg["Total_Revenue"] / seg["Total_Revenue"].sum()
    return seg.sort_values("Total_Revenue", ascending=False).round(2)


def plot_rfm(rfm: pd.DataFrame, seg: pd.DataFrame, out: str) -> None:
    """RFM distributions, segment sizes / revenue, and an R-vs-F heatmap."""
    # Distributions of the raw metrics
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a, col, color in zip(ax, ["Recency", "Frequency", "Monetary"], ["#1f77b4", "#2ca02c", "#d62728"]):
        data = rfm[col]
        sns.histplot(data[data <= data.quantile(0.98)], bins=30, color=color, ax=a)
        a.set_title(f"{col} Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "rfm_distributions.png"), dpi=150)
    plt.close()

    # Segment sizes and revenue share
    order = seg.sort_values("Customers", ascending=True).index
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    ax[0].barh(order, seg.loc[order, "Customers"], color="#4c72b0")
    ax[0].set_title("Customers per Segment")
    ax[1].barh(order, seg.loc[order, "Revenue_%"], color="#55a868")
    ax[1].set_title("Revenue Share per Segment (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "rfm_segments.png"), dpi=150)
    plt.close()

    # Average monetary value by R and F score
    pivot = rfm.pivot_table(index="R_Score", columns="F_Score", values="Monetary", aggfunc="mean")
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(pivot.sort_index(ascending=False), annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Average Spend by Recency Score (rows) and Frequency Score (cols)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "rfm_heatmap.png"), dpi=150)
    plt.close()

    # Scatter: Frequency vs Monetary coloured by segment
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Segment", alpha=0.7, s=35)
    plt.yscale("log")
    plt.title("Frequency vs Monetary by Segment (log y)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "rfm_scatter.png"), dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# 6. COHORT ANALYSIS
# --------------------------------------------------------------------------
def compute_cohorts(df: pd.DataFrame):
    """
    Monthly acquisition cohorts.

    cohort_month = month of the customer's FIRST purchase.
    cohort_index = months elapsed since the cohort month (0 = first month).
    Retention(c, k) = active customers of cohort c in month k / size of c.
    """
    df = df.copy()
    df["CohortMonth"] = df.groupby("CustomerID")["InvoiceDate"].transform("min").dt.to_period("M")
    df["CohortIndex"] = (
        (df["InvoiceMonth"].dt.year - df["CohortMonth"].dt.year) * 12
        + (df["InvoiceMonth"].dt.month - df["CohortMonth"].dt.month)
    )

    counts = (
        df.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
        .nunique()
        .reset_index()
        .pivot(index="CohortMonth", columns="CohortIndex", values="CustomerID")
    )
    cohort_sizes = counts[0]
    retention = counts.divide(cohort_sizes, axis=0)

    revenue = (
        df.groupby(["CohortMonth", "CohortIndex"])["TotalPrice"]
        .sum()
        .reset_index()
        .pivot(index="CohortMonth", columns="CohortIndex", values="TotalPrice")
    )
    return counts, retention, cohort_sizes, revenue


def plot_cohorts(retention: pd.DataFrame, cohort_sizes: pd.Series, out: str) -> None:
    """Retention heatmap and retention curves."""
    ret = retention.copy()
    ret.index = ret.index.astype(str)

    plt.figure(figsize=(14, 7))
    sns.heatmap(ret, annot=True, fmt=".0%", cmap="YlGnBu", vmin=0, vmax=0.6,
                cbar_kws={"label": "Retention rate"}, annot_kws={"size": 8})
    plt.title("Monthly Cohort Retention")
    plt.xlabel("Months since first purchase")
    plt.ylabel("Cohort (first purchase month)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "cohort_retention_heatmap.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for cohort, row in ret.iterrows():
        plt.plot(row.index, row.values * 100, alpha=0.35, linewidth=1)
    avg = retention.mean(axis=0) * 100
    plt.plot(avg.index, avg.values, color="black", linewidth=3, marker="o", label="Average of all cohorts")
    plt.title("Cohort Retention Curves")
    plt.xlabel("Months since first purchase")
    plt.ylabel("Retention (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "cohort_retention_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4.5))
    plt.bar(cohort_sizes.index.astype(str), cohort_sizes.values, color="#8172b2")
    plt.title("New Customers per Cohort")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "cohort_sizes.png"), dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# 7. INSIGHTS
# --------------------------------------------------------------------------
def print_insights(headline: dict, log: dict, seg: pd.DataFrame, retention: pd.DataFrame) -> str:
    """Build a plain-text insights summary from the computed results."""
    lines = []
    add = lines.append

    add("=" * 70)
    add("DATA CLEANING SUMMARY")
    add("=" * 70)
    add(f"Raw rows                          : {log['raw_rows']:,}")
    add(f"Dropped (bad dates)               : {log['raw_rows'] - log['after_drop_bad_dates']:,}")
    add(f"Dropped (missing CustomerID)      : {log['after_drop_bad_dates'] - log['after_drop_missing_customer']:,}")
    add(f"Dropped (cancellations)           : {log['after_drop_missing_customer'] - log['after_drop_cancellations']:,}")
    add(f"Dropped (qty/price <= 0)          : {log['after_drop_cancellations'] - log['after_drop_nonpositive_qty_price']:,}")
    add(f"Dropped (duplicates)              : {log['after_drop_nonpositive_qty_price'] - log['after_drop_duplicates']:,}")
    add(f"Clean rows used for analysis      : {log['clean_rows']:,}")

    add("")
    add("=" * 70)
    add("BUSINESS OVERVIEW")
    add("=" * 70)
    add(f"Total revenue        : {headline['total_revenue']:,.2f}")
    add(f"Total orders         : {headline['total_orders']:,}")
    add(f"Unique customers     : {headline['total_customers']:,}")
    add(f"Average order value  : {headline['avg_order_value']:,.2f}")
    add(f"Peak revenue month   : {headline['peak_month']}")
    add(f"Top country          : {headline['top_country']}")

    add("")
    add("=" * 70)
    add("RFM SEGMENT SUMMARY")
    add("=" * 70)
    add(seg[["Customers", "Customer_%", "Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Revenue_%"]].to_string())

    add("")
    add("=" * 70)
    add("KEY INSIGHTS")
    add("=" * 70)

    top_seg = seg.index[0]
    champs = seg.loc["Champions"] if "Champions" in seg.index else None
    if champs is not None:
        add(f"1. Champions are {champs['Customer_%']:.1f}% of customers but generate "
            f"{champs['Revenue_%']:.1f}% of revenue - protect them with loyalty perks and early access.")
    add(f"2. The highest-revenue segment is '{top_seg}' ({seg.loc[top_seg, 'Revenue_%']:.1f}% of revenue).")

    for name, advice in [
        ("At Risk", "send win-back offers before they churn"),
        ("Can't Lose Them", "personal outreach - they were big spenders and have gone quiet"),
        ("Hibernating", "low-cost reactivation (email/discount) or let go"),
        ("New Customers", "welcome series and a second-purchase incentive"),
        ("Potential Loyalists", "membership / points programme to lift frequency"),
    ]:
        if name in seg.index:
            row = seg.loc[name]
            add(f"- {name}: {int(row['Customers'])} customers ({row['Revenue_%']:.1f}% of revenue) -> {advice}.")

    avg_ret = retention.mean(axis=0)
    add("")
    add("Cohort retention (average across cohorts):")
    for k in [1, 2, 3, 6]:
        if k in avg_ret.index and not np.isnan(avg_ret[k]):
            add(f"- Month {k}: {avg_ret[k]:.1%}")
    if 1 in avg_ret.index:
        add(f"3. Only {avg_ret[1]:.1%} of customers return in the month after their first purchase - "
            f"the biggest drop-off is right after the first order, so onboarding and "
            f"second-purchase campaigns have the highest leverage.")
    add("4. Retention flattens after the early months: customers who survive that first drop tend to stay, "
        "which is the loyal core worth nurturing.")
    add("5. Compare cohorts row by row in the heatmap: a newer cohort with higher retention than older ones "
        "means a recent acquisition or product change is working.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="RFM and Cohort Analysis")
    parser.add_argument("--data", default="online_retail_sample.csv", help="path to the transactions CSV")
    parser.add_argument("--out", default="output", help="folder for tables and charts")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"Loading {args.data} ...")
    raw = load_data(args.data)

    print("Cleaning data ...")
    df, log = clean_data(raw)
    df = add_features(df)

    print("Running EDA ...")
    headline = run_eda(df, args.out)

    print("Computing RFM ...")
    rfm, snapshot = compute_rfm(df)
    seg = summarize_segments(rfm)
    plot_rfm(rfm, seg, args.out)
    print(f"Snapshot date used for Recency: {snapshot.date()}")

    print("Running cohort analysis ...")
    counts, retention, cohort_sizes, cohort_revenue = compute_cohorts(df)
    plot_cohorts(retention, cohort_sizes, args.out)

    # Save tables
    rfm.to_csv(os.path.join(args.out, "rfm_customer_table.csv"))
    seg.to_csv(os.path.join(args.out, "rfm_segment_summary.csv"))
    counts.to_csv(os.path.join(args.out, "cohort_customer_counts.csv"))
    retention.round(4).to_csv(os.path.join(args.out, "cohort_retention_table.csv"))
    cohort_revenue.round(2).to_csv(os.path.join(args.out, "cohort_revenue_table.csv"))

    insights = print_insights(headline, log, seg, retention)
    print("\n" + insights)
    with open(os.path.join(args.out, "insights_summary.txt"), "w", encoding="utf-8") as f:
        f.write(insights)

    print(f"\nDone. Tables and charts saved in: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
