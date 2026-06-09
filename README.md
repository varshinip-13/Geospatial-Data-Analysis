# Task 4 — Geospatial Data Analysis for Business Expansion

**Virtual Work Lab Internship | Data Analytics Track**

Analyze location-based sales data to identify optimal areas for business expansion. Visualize sales performance geographically and detect regions with high demand but low market presence.

---

## 📁 Project Structure

```
geospatial_analysis/
├── data/
│   └── sales_data.csv              # 100 US cities: sales, demand, population, penetration
├── notebooks/
│   └── Task4_Geospatial_Analysis.ipynb   # Step-by-step analysis notebook
├── outputs/                         # Generated visualizations (auto-created)
│   ├── interactive_map.html         # Folium interactive map
│   ├── analysis_dashboard.png       # Multi-panel static dashboard
│   └── demand_penetration_matrix.png
├── geospatial_analysis.py           # Main analysis script
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the main script
```bash
python geospatial_analysis.py
```

### 3. Or open the notebook
```bash
jupyter notebook notebooks/Task4_Geospatial_Analysis.ipynb
```

---

## 📊 What the Analysis Does

| Step | Description |
|------|-------------|
| **Load Data** | 100 US cities with sales revenue, store count, population, demand index, market penetration |
| **Feature Engineering** | Computes an **Opportunity Score** per city based on demand, low penetration, and population size |
| **Interactive Map** | Folium map with demand heatmap, existing store markers, and expansion target flags |
| **Static Dashboard** | 6-panel matplotlib dashboard: US map, top opportunities, regional revenue, demand-penetration matrix |
| **Expansion Report** | Ranked list of priority cities with no stores but high opportunity scores |

---

## 🎯 Key Outputs

- **`outputs/interactive_map.html`** — Open in browser; hover/click markers for details
- **`outputs/analysis_dashboard.png`** — Full dashboard image for reporting
- **Console Report** — Top 10 ranked expansion cities with scores

---

## 💡 Opportunity Score Formula

```
Opportunity Score =
  (demand_index / 100) × 0.50          # High demand weight
+ ((100 - market_penetration) / 100) × 0.35   # Low competition weight
+ (population / max_population) × 0.15  # Market size weight
```

Cities with `store_count == 0` and `opportunity_score ≥ 60` are flagged as **Expansion Targets**.

---

## 📦 Dependencies

- `pandas`, `numpy` — data processing
- `folium` — interactive geospatial maps
- `matplotlib`, `seaborn` — static visualizations
- `scipy` — statistical utilities
