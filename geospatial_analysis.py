"""
Geospatial Data Analysis for Business Expansion
Task 4 - Virtual Work Lab Internship
Author: Intern
Description: Analyzes location-based sales data to identify optimal areas
             for business expansion using geospatial visualization.
"""

import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, MarkerCluster
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from scipy.stats import zscore
import warnings
import os

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────

def load_data(filepath="data/sales_data.csv"):
    df = pd.read_csv(filepath)
    print("=" * 55)
    print("  GEOSPATIAL BUSINESS EXPANSION ANALYSIS")
    print("=" * 55)
    print(f"\n📦 Dataset loaded: {len(df)} cities across {df['state'].nunique()} states")
    print(f"📊 Columns: {list(df.columns)}")
    print(f"\n🔍 Quick Stats:")
    print(f"   Total Sales Revenue : ${df['sales_revenue'].sum():,.0f}")
    print(f"   Cities WITH stores  : {(df['store_count'] > 0).sum()}")
    print(f"   Cities WITHOUT stores: {(df['store_count'] == 0).sum()}")
    print(f"   Avg Demand Index    : {df['demand_index'].mean():.1f}")
    return df


# ─────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────

def engineer_features(df):
    # Opportunity Score: high demand + low/no penetration
    df["opportunity_score"] = (
        (df["demand_index"] / 100) * 0.5 +
        ((100 - df["market_penetration"]) / 100) * 0.35 +
        (df["population"] / df["population"].max()) * 0.15
    ) * 100

    df["opportunity_score"] = df["opportunity_score"].round(2)

    # Tier classification
    df["city_tier"] = pd.cut(
        df["sales_revenue"],
        bins=[0, 300_000, 700_000, 2_000_000, float("inf")],
        labels=["Tier 4 (Low)", "Tier 3 (Mid)", "Tier 2 (High)", "Tier 1 (Premium)"]
    )

    # Expansion target: no store + high opportunity
    df["expansion_target"] = (
        (df["store_count"] == 0) & (df["opportunity_score"] >= 60)
    )

    print(f"\n✅ Features engineered.")
    print(f"   🎯 Expansion targets identified: {df['expansion_target'].sum()} cities")
    return df


# ─────────────────────────────────────────
# 3. INTERACTIVE FOLIUM MAP
# ─────────────────────────────────────────

def create_interactive_map(df, output_path="outputs/interactive_map.html"):
    m = folium.Map(location=[39.5, -98.35], zoom_start=5, tiles="CartoDB positron")

    # ── Heat layer: demand intensity ──────
    heat_data = df[["latitude", "longitude", "demand_index"]].values.tolist()
    HeatMap(heat_data, radius=25, blur=20, max_zoom=10,
            gradient={"0.3": "#fff7bc", "0.6": "#fd8d3c", "1.0": "#bd0026"},
            name="Demand Heatmap").add_to(m)

    # ── Markers: existing stores ──────────
    store_cluster = MarkerCluster(name="Existing Stores")
    existing = df[df["store_count"] > 0]
    for _, row in existing.iterrows():
        radius = 6 + row["store_count"] * 2
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=radius,
            color="#1a6b3c",
            fill=True,
            fill_color="#2ecc71",
            fill_opacity=0.8,
            popup=folium.Popup(
                f"""<b>{row['city']}, {row['state']}</b><br>
                Stores: {row['store_count']}<br>
                Revenue: ${row['sales_revenue']:,}<br>
                Demand Index: {row['demand_index']}<br>
                Penetration: {row['market_penetration']}%""",
                max_width=220
            ),
            tooltip=f"✅ {row['city']} ({row['store_count']} stores)"
        ).add_to(store_cluster)
    store_cluster.add_to(m)

    # ── Markers: expansion targets ────────
    targets = df[df["expansion_target"] == True].sort_values("opportunity_score", ascending=False)
    for _, row in targets.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=10,
            color="#c0392b",
            fill=True,
            fill_color="#e74c3c",
            fill_opacity=0.75,
            popup=folium.Popup(
                f"""<b>🎯 EXPANSION TARGET</b><br>
                <b>{row['city']}, {row['state']}</b><br>
                Opportunity Score: <b>{row['opportunity_score']:.1f}</b><br>
                Demand Index: {row['demand_index']}<br>
                Population: {row['population']:,}<br>
                Market Penetration: {row['market_penetration']}%""",
                max_width=230
            ),
            tooltip=f"🎯 {row['city']} — Score: {row['opportunity_score']:.0f}"
        ).add_to(m)

    # ── Legend ────────────────────────────
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                background:white;padding:14px 18px;border-radius:8px;
                box-shadow:2px 2px 8px rgba(0,0,0,0.3);font-family:Arial;font-size:13px;">
      <b style="font-size:14px;">Legend</b><br>
      <span style="color:#2ecc71;font-size:18px;">●</span> Existing Store Location<br>
      <span style="color:#e74c3c;font-size:18px;">●</span> Expansion Target (High Opportunity)<br>
      <span style="background:linear-gradient(to right,#fff7bc,#fd8d3c,#bd0026);
                   display:inline-block;width:60px;height:10px;vertical-align:middle;
                   border-radius:3px;"></span> Demand Heatmap
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl().add_to(m)
    os.makedirs("outputs", exist_ok=True)
    m.save(output_path)
    print(f"\n🗺️  Interactive map saved → {output_path}")
    return m


# ─────────────────────────────────────────
# 4. STATIC VISUALIZATIONS
# ─────────────────────────────────────────

def create_static_visuals(df, output_path="outputs/analysis_dashboard.png"):
    os.makedirs("outputs", exist_ok=True)
    fig = plt.figure(figsize=(22, 18), facecolor="#0d1117")
    fig.suptitle("Geospatial Business Expansion Analysis",
                 fontsize=22, fontweight="bold", color="white", y=0.98)

    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35,
                          left=0.06, right=0.97, top=0.93, bottom=0.05)

    ax_map   = fig.add_subplot(gs[0, :])   # Full-width map
    ax_opp   = fig.add_subplot(gs[1, 0:2]) # Opportunity scores
    ax_reg   = fig.add_subplot(gs[1, 2])   # Region breakdown
    ax_scat  = fig.add_subplot(gs[2, 0])   # Demand vs penetration
    ax_rev   = fig.add_subplot(gs[2, 1])   # Revenue by region
    ax_top   = fig.add_subplot(gs[2, 2])   # Top expansion cities

    DARK  = "#0d1117"
    MID   = "#161b22"
    LIGHT = "#c9d1d9"
    GREEN = "#2ecc71"
    RED   = "#e74c3c"
    BLUE  = "#3498db"
    GOLD  = "#f39c12"

    def style_ax(ax):
        ax.set_facecolor(MID)
        ax.tick_params(colors=LIGHT, labelsize=8)
        ax.xaxis.label.set_color(LIGHT)
        ax.yaxis.label.set_color(LIGHT)
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # ── A. US scatter map ─────────────────
    ax_map.set_facecolor("#0a1628")
    ax_map.set_xlim(-130, -65); ax_map.set_ylim(23, 52)
    ax_map.tick_params(colors=LIGHT, labelsize=8)
    ax_map.set_title("Sales Coverage & Expansion Opportunity Map", color="white", fontsize=13, pad=8)
    for spine in ax_map.spines.values():
        spine.set_edgecolor("#30363d")

    # Background grid
    ax_map.grid(True, linestyle="--", alpha=0.15, color="white")

    no_store = df[df["store_count"] == 0]
    has_store = df[df["store_count"] > 0]
    targets_df = df[df["expansion_target"] == True]

    sc = ax_map.scatter(no_store["longitude"], no_store["latitude"],
                        c=no_store["demand_index"], cmap="YlOrRd",
                        s=40, alpha=0.6, zorder=2, label="No Store (demand color)")
    ax_map.scatter(has_store["longitude"], has_store["latitude"],
                   c=GREEN, s=has_store["store_count"] * 30 + 40,
                   alpha=0.9, zorder=3, label="Existing Store")
    ax_map.scatter(targets_df["longitude"], targets_df["latitude"],
                   c=RED, s=120, marker="*", zorder=4, label="Expansion Target")

    plt.colorbar(sc, ax=ax_map, label="Demand Index", shrink=0.6,
                 ).ax.yaxis.set_tick_params(color=LIGHT, labelcolor=LIGHT)
    ax_map.legend(loc="lower left", fontsize=8, facecolor=MID, labelcolor=LIGHT,
                  edgecolor="#30363d")

    # ── B. Top 15 Opportunity Scores ──────
    style_ax(ax_opp)
    top15 = df[df["expansion_target"]].nlargest(15, "opportunity_score")
    colors_bar = [RED if s >= 70 else GOLD for s in top15["opportunity_score"]]
    bars = ax_opp.barh(top15["city"], top15["opportunity_score"],
                       color=colors_bar, edgecolor="#30363d", height=0.65)
    ax_opp.set_xlabel("Opportunity Score")
    ax_opp.set_title("Top 15 Expansion Opportunity Cities", fontsize=11)
    ax_opp.axvline(70, color=RED, linestyle="--", alpha=0.5, linewidth=1.2)
    for bar, val in zip(bars, top15["opportunity_score"]):
        ax_opp.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}", va="center", color=LIGHT, fontsize=7.5)

    # ── C. Region distribution ────────────
    style_ax(ax_reg)
    reg_sales = df.groupby("region")["sales_revenue"].sum().sort_values()
    colors_reg = [GREEN, BLUE, GOLD, RED, "#9b59b6"][:len(reg_sales)]
    ax_reg.barh(reg_sales.index, reg_sales.values / 1e6, color=colors_reg, edgecolor="#30363d")
    ax_reg.set_xlabel("Revenue ($M)")
    ax_reg.set_title("Sales Revenue by Region", fontsize=11)
    ax_reg.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}M"))

    # ── D. Demand vs Penetration scatter ──
    style_ax(ax_scat)
    sc2 = ax_scat.scatter(df["demand_index"], df["market_penetration"],
                          c=df["opportunity_score"], cmap="plasma",
                          s=df["population"] / 20000 + 20, alpha=0.75, edgecolors="none")
    ax_scat.axhline(40, color=RED, linestyle="--", alpha=0.5, linewidth=1)
    ax_scat.axvline(70, color=RED, linestyle="--", alpha=0.5, linewidth=1)
    ax_scat.set_xlabel("Demand Index")
    ax_scat.set_ylabel("Market Penetration (%)")
    ax_scat.set_title("Demand vs Penetration\n(bubble = population)", fontsize=10)
    ax_scat.text(71, 2, "High Demand\nLow Penetration\n→ OPPORTUNITY",
                 color=RED, fontsize=7, alpha=0.9)
    plt.colorbar(sc2, ax=ax_scat, label="Opportunity", shrink=0.8
                 ).ax.yaxis.set_tick_params(color=LIGHT, labelcolor=LIGHT)

    # ── E. Revenue contribution pie/bar ───
    style_ax(ax_rev)
    tier_rev = df.groupby("city_tier", observed=True)["sales_revenue"].sum() / 1e6
    colors_t = [RED, GOLD, BLUE, "#95a5a6"]
    ax_rev.bar(range(len(tier_rev)), tier_rev.values, color=colors_t[:len(tier_rev)],
               edgecolor="#30363d")
    ax_rev.set_xticks(range(len(tier_rev)))
    ax_rev.set_xticklabels(tier_rev.index, rotation=15, ha="right", fontsize=7)
    ax_rev.set_ylabel("Revenue ($M)")
    ax_rev.set_title("Revenue by City Tier", fontsize=11)
    ax_rev.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}M"))

    # ── F. Top cities table ───────────────
    style_ax(ax_top)
    ax_top.axis("off")
    top5 = df[df["expansion_target"]].nlargest(5, "opportunity_score")[
        ["city", "state", "demand_index", "population", "opportunity_score"]
    ]
    table_data = [
        [r["city"], r["state"], r["demand_index"], f"{r['population']:,}", f"{r['opportunity_score']:.1f}"]
        for _, r in top5.iterrows()
    ]
    tbl = ax_top.table(
        cellText=table_data,
        colLabels=["City", "ST", "Demand", "Population", "Score"],
        loc="center", cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.6)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#30363d")
        if row == 0:
            cell.set_facecolor("#1f6feb")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif row % 2 == 0:
            cell.set_facecolor("#161b22")
            cell.get_text().set_color(LIGHT)
        else:
            cell.set_facecolor("#0d1117")
            cell.get_text().set_color(LIGHT)
    ax_top.set_title("🎯 Top 5 Priority Expansion Cities", color="white",
                     fontsize=11, pad=12)

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=DARK, edgecolor="none")
    print(f"📊 Static dashboard saved → {output_path}")
    plt.close()


# ─────────────────────────────────────────
# 5. EXPANSION REPORT
# ─────────────────────────────────────────

def generate_report(df):
    targets = df[df["expansion_target"]].sort_values("opportunity_score", ascending=False)

    print("\n" + "=" * 55)
    print("  EXPANSION OPPORTUNITY REPORT")
    print("=" * 55)
    print(f"\nTotal cities analyzed   : {len(df)}")
    print(f"Cities with stores      : {(df['store_count'] > 0).sum()}")
    print(f"Expansion targets found : {len(targets)}")

    print("\n🏆 TOP 10 PRIORITY CITIES FOR EXPANSION:")
    print("-" * 55)
    print(f"{'Rank':<5} {'City':<20} {'State':<6} {'Demand':>7} {'Pop':>10} {'Score':>7}")
    print("-" * 55)
    for i, (_, row) in enumerate(targets.head(10).iterrows(), 1):
        print(f"{i:<5} {row['city']:<20} {row['state']:<6} "
              f"{row['demand_index']:>7} {row['population']:>10,} {row['opportunity_score']:>7.1f}")

    print("\n📍 REGIONAL SUMMARY:")
    print("-" * 55)
    reg_sum = df.groupby("region").agg(
        Cities=("city", "count"),
        Stores=("store_count", "sum"),
        Revenue=("sales_revenue", "sum"),
        Targets=("expansion_target", "sum")
    ).reset_index()
    print(reg_sum.to_string(index=False))

    print("\n✅ Analysis complete. Outputs saved in /outputs/")
    return targets


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    df = load_data("data/sales_data.csv")
    df = engineer_features(df)
    create_interactive_map(df)
    create_static_visuals(df)
    generate_report(df)
