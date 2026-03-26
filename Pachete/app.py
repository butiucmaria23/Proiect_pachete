import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Airbnb NYC Analysis",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3, .big-title {
    font-family: 'Syne', sans-serif !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f0f0f;
    border-right: 1px solid #222;
}
section[data-testid="stSidebar"] * {
    color: #e8e8e8 !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stFileUploader label {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #888 !important;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: #f7f5f0;
    border: 1px solid #e0dcd5;
    border-radius: 12px;
    padding: 16px 20px;
}
div[data-testid="metric-container"] label {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888 !important;
}
div[data-testid="metric-container"] [data-testid="metric-value"] {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    color: #1a1a1a !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Syne', sans-serif !important;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.05em;
}

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #1a1a1a;
    border-left: 3px solid #FF5A5F;
    padding-left: 10px;
    margin: 24px 0 12px 0;
}

/* Hero */
.hero {
    background: #1a1a1a;
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 24px;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #fff;
    margin: 0;
    line-height: 1.2;
}
.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.95rem;
    color: #aaa;
    margin: 6px 0 0 0;
}
.tag {
    display: inline-block;
    background: #FF5A5F;
    color: #fff;
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 20px;
    margin-right: 6px;
    margin-bottom: 4px;
}

/* Cluster badge */
.cluster-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🗽 Airbnb NYC")
    st.markdown("---")
    uploaded = st.file_uploader("Upload AB_NYC_2019.csv", type=["csv"])
    st.markdown("---")
    st.markdown("**Navigation**")
    page = st.radio(
        "",
        ["📋 Overview", "📊 Exploratory Analysis", "🔬 Clustering", "📈 Regression", "🗺️ Map"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("<span style='font-size:0.75rem;color:#555;'>AB_NYC_2019 dataset · 2019</span>", unsafe_allow_html=True)

# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data
def load_and_process(file):
    df = pd.read_csv(file)

    # Missing values
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["name"] = df["name"].fillna("Unknown")
    df["host_name"] = df["host_name"].fillna("Unknown")

    # Outlier removal via IQR
    def iqr_filter(series):
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

    lp, up = iqr_filter(df["price"])
    ln, un = iqr_filter(df["minimum_nights"])
    df_f = df[
        (df["price"] >= lp) & (df["price"] <= up) &
        (df["minimum_nights"] >= ln) & (df["minimum_nights"] <= un)
    ].copy()

    # Borough merge
    borough_summary = df_f.groupby("neighbourhood_group").agg(
        borough_avg_price=("price", "mean"),
        borough_median_price=("price", "median"),
        borough_listing_count=("id", "count")
    ).reset_index()
    df_merged = df_f.merge(borough_summary, on="neighbourhood_group", how="left")
    df_merged["price_vs_borough_avg"] = df_merged["price"] - df_merged["borough_avg_price"]

    # Encoding
    df_encoded = pd.get_dummies(df_merged, columns=["room_type", "neighbourhood_group"], drop_first=False)

    # Scaling
    scale_cols = ["price", "minimum_nights", "number_of_reviews",
                  "reviews_per_month", "calculated_host_listings_count", "availability_365"]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_encoded[scale_cols])
    df_scaled = pd.DataFrame(scaled, columns=[c + "_scaled" for c in scale_cols], index=df_encoded.index)
    df_model = pd.concat([df_encoded.reset_index(drop=True), df_scaled.reset_index(drop=True)], axis=1)

    # Clustering
    cluster_cols = [c + "_scaled" for c in scale_cols]
    X_cl = df_model[cluster_cols].fillna(0)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_model["cluster"] = kmeans.fit_predict(X_cl)

    return df, df_f, df_merged, df_encoded, df_model

# ── Matplotlib style ──────────────────────────────────────────────────────────
AIRBNB_RED = "#FF5A5F"
AIRBNB_DARK = "#1a1a1a"
PALETTE = ["#FF5A5F", "#484848", "#767676", "#FC642D", "#00A699"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.edgecolor": "#ddd",
    "axes.labelcolor": "#444",
    "xtick.color": "#666",
    "ytick.color": "#666",
    "figure.facecolor": "#fafaf8",
    "axes.facecolor": "#fafaf8",
    "grid.color": "#eee",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})

# ── No file state ─────────────────────────────────────────────────────────────
if uploaded is None:
    st.markdown("""
    <div class='hero'>
        <div>
            <p class='hero-title'>Airbnb NYC<br>Analysis Dashboard</p>
            <p class='hero-sub'>Upload the <strong>AB_NYC_2019.csv</strong> dataset via the sidebar to get started.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.info("👈 Use the sidebar to upload your dataset. You can download AB_NYC_2019.csv from [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).")

    st.markdown("### What's inside")
    cols = st.columns(4)
    features = [
        ("📋", "Overview", "Dataset summary, missing values & outlier treatment"),
        ("📊", "Exploratory", "Price distributions, borough & room type breakdowns"),
        ("🔬", "Clustering", "KMeans market segmentation (3 clusters)"),
        ("📈", "Regression", "OLS log-price model with encoded features"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(f"**{icon} {title}**")
            st.caption(desc)
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Processing dataset…"):
    df, df_f, df_merged, df_encoded, df_model = load_and_process(uploaded)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📋 Overview":
    st.markdown("""
    <div class='hero'>
        <div>
            <p class='hero-title'>Airbnb NYC<br>Analysis Dashboard</p>
            <p class='hero-sub'>New York City · 2019 · AB_NYC_2019 dataset</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Listings", f"{len(df):,}")
    c2.metric("After Cleaning", f"{len(df_f):,}")
    c3.metric("Boroughs", df_f["neighbourhood_group"].nunique())
    c4.metric("Avg Price", f"${df_f['price'].mean():.0f}")
    c5.metric("Median Price", f"${df_f['price'].median():.0f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Missing Values</div>", unsafe_allow_html=True)
        mv = df.isnull().sum()
        mv_pct = (mv / len(df) * 100).round(2)
        mv_df = pd.DataFrame({"Missing": mv, "% of Total": mv_pct})
        mv_df = mv_df[mv_df["Missing"] > 0]
        st.dataframe(mv_df.style.format({"% of Total": "{:.2f}%"}), use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Outlier Removal (IQR)</div>", unsafe_allow_html=True)
        Q1p, Q3p = df["price"].quantile(0.25), df["price"].quantile(0.75)
        IQRp = Q3p - Q1p
        Q1n, Q3n = df["minimum_nights"].quantile(0.25), df["minimum_nights"].quantile(0.75)
        IQRn = Q3n - Q1n
        outlier_df = pd.DataFrame({
            "Variable": ["price", "minimum_nights"],
            "Q1": [Q1p, Q1n],
            "Q3": [Q3p, Q3n],
            "IQR": [IQRp, IQRn],
            "Lower Bound": [Q1p - 1.5*IQRp, Q1n - 1.5*IQRn],
            "Upper Bound": [Q3p + 1.5*IQRp, Q3n + 1.5*IQRn],
            "Outliers Removed": [
                ((df["price"] < Q1p - 1.5*IQRp) | (df["price"] > Q3p + 1.5*IQRp)).sum(),
                ((df["minimum_nights"] < Q1n - 1.5*IQRn) | (df["minimum_nights"] > Q3n + 1.5*IQRn)).sum(),
            ]
        })
        st.dataframe(outlier_df.set_index("Variable").style.format("{:.2f}"), use_container_width=True)

    st.markdown("<div class='section-header'>Descriptive Statistics</div>", unsafe_allow_html=True)
    num_cols = ["price", "minimum_nights", "number_of_reviews", "reviews_per_month",
                "calculated_host_listings_count", "availability_365"]
    st.dataframe(df_f[num_cols].describe().T.style.format("{:.2f}"), use_container_width=True)

    st.markdown("<div class='section-header'>Dataset Preview</div>", unsafe_allow_html=True)
    st.dataframe(df_f.head(20), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPLORATORY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Exploratory Analysis":
    st.markdown("## Exploratory Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["Price Distribution", "By Borough", "By Room Type", "Scatter"])

    with tab1:
        st.markdown("<div class='section-header'>Distribution of Airbnb Prices (after outlier removal)</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(df_f["price"], bins=40, color=AIRBNB_RED, edgecolor="white", linewidth=0.4, alpha=0.9)
        ax.set_xlabel("Price (USD)", fontsize=11)
        ax.set_ylabel("Number of Listings", fontsize=11)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.axvline(df_f["price"].mean(), color=AIRBNB_DARK, linestyle="--", linewidth=1.2, label=f"Mean: ${df_f['price'].mean():.0f}")
        ax.axvline(df_f["price"].median(), color="#00A699", linestyle="--", linewidth=1.2, label=f"Median: ${df_f['price'].median():.0f}")
        ax.legend(fontsize=10)
        ax.grid(axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab2:
        st.markdown("<div class='section-header'>Price Statistics by Borough</div>", unsafe_allow_html=True)
        pb = df_f.groupby("neighbourhood_group").agg(
            Average=("price", "mean"),
            Median=("price", "median"),
            Listings=("id", "count")
        ).sort_values("Average", ascending=False)
        st.dataframe(pb.style.format({"Average": "${:.2f}", "Median": "${:.2f}", "Listings": "{:,}"}), use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(pb))]
        axes[0].bar(pb.index, pb["Average"], color=colors, edgecolor="white", linewidth=0.5)
        axes[0].set_title("Average Price by Borough", fontsize=12, fontweight="bold", color=AIRBNB_DARK)
        axes[0].set_ylabel("USD")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].grid(axis="y")

        axes[1].bar(pb.index, pb["Listings"], color=colors, edgecolor="white", linewidth=0.5)
        axes[1].set_title("Listings by Borough", fontsize=12, fontweight="bold", color=AIRBNB_DARK)
        axes[1].set_ylabel("Count")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        axes[1].grid(axis="y")

        fig.tight_layout(pad=2)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab3:
        st.markdown("<div class='section-header'>Price Statistics by Room Type</div>", unsafe_allow_html=True)
        pr = df_f.groupby("room_type").agg(
            Average=("price", "mean"),
            Median=("price", "median"),
            Listings=("id", "count"),
            Avg_Reviews=("number_of_reviews", "mean")
        ).sort_values("Average", ascending=False)
        st.dataframe(pr.style.format({"Average": "${:.2f}", "Median": "${:.2f}", "Listings": "{:,}", "Avg_Reviews": "{:.1f}"}), use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        colors = PALETTE[:len(pr)]
        axes[0].bar(pr.index, pr["Average"], color=colors, edgecolor="white")
        axes[0].set_title("Average Price by Room Type", fontsize=12, fontweight="bold", color=AIRBNB_DARK)
        axes[0].set_ylabel("USD")
        axes[0].tick_params(axis="x", rotation=15)
        axes[0].grid(axis="y")

        axes[1].bar(pr.index, pr["Listings"], color=colors, edgecolor="white")
        axes[1].set_title("Listings by Room Type", fontsize=12, fontweight="bold", color=AIRBNB_DARK)
        axes[1].set_ylabel("Count")
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        axes[1].grid(axis="y")

        fig.tight_layout(pad=2)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("<div class='section-header'>Price by Borough × Room Type</div>", unsafe_allow_html=True)
        pivot = df_f.pivot_table(values="price", index="neighbourhood_group",
                                  columns="room_type", aggfunc="mean")
        st.dataframe(pivot.style.format("${:.2f}").background_gradient(cmap="YlOrRd", axis=None), use_container_width=True)

    with tab4:
        st.markdown("<div class='section-header'>Price vs Number of Reviews</div>", unsafe_allow_html=True)
        sample = df_f.sample(min(3000, len(df_f)), random_state=42)
        fig, ax = plt.subplots(figsize=(9, 5))
        scatter = ax.scatter(
            sample["number_of_reviews"], sample["price"],
            c=sample["availability_365"], cmap="RdYlGn",
            alpha=0.45, s=18, edgecolors="none"
        )
        plt.colorbar(scatter, ax=ax, label="Availability (days/year)")
        ax.set_xlabel("Number of Reviews")
        ax.set_ylabel("Price (USD)")
        ax.set_title("Price vs Reviews (colored by Availability)", fontsize=12, fontweight="bold", color=AIRBNB_DARK)
        ax.grid(True)
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Clustering":
    st.markdown("## KMeans Clustering (k=3)")
    st.caption("Listings are grouped into 3 market segments based on 6 scaled numerical features.")

    cluster_counts = df_model["cluster"].value_counts().sort_index()

    c1, c2, c3 = st.columns(3)
    cluster_colors = [AIRBNB_RED, "#484848", "#00A699"]
    cluster_names = ["Segment A", "Segment B", "Segment C"]
    for i, (col, cnt) in enumerate(zip([c1, c2, c3], cluster_counts)):
        col.metric(f"{cluster_names[i]} (Cluster {i})", f"{cnt:,} listings")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Cluster Distribution</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(
            [f"Cluster {i}" for i in cluster_counts.index],
            cluster_counts.values,
            color=cluster_colors, edgecolor="white"
        )
        ax.set_ylabel("Number of Listings")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>Cluster Profiles</div>", unsafe_allow_html=True)
        profile_cols = ["price", "minimum_nights", "number_of_reviews",
                        "reviews_per_month", "calculated_host_listings_count", "availability_365"]
        profile = df_model.groupby("cluster")[profile_cols].mean().round(2)
        st.dataframe(
            profile.style
                .format({"price": "${:.2f}"})
                .background_gradient(cmap="YlOrRd", axis=0),
            use_container_width=True
        )

    st.markdown("<div class='section-header'>Price Distribution by Cluster</div>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, color in enumerate(cluster_colors):
        data = df_model[df_model["cluster"] == i]["price"]
        ax.hist(data, bins=40, alpha=0.65, color=color, label=f"Cluster {i} (n={len(data):,})",
                edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis="y")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("<div class='section-header'>Cluster × Borough Breakdown</div>", unsafe_allow_html=True)
    borough_col = "neighbourhood_group" if "neighbourhood_group" in df_model.columns else None
    if borough_col:
        cross = pd.crosstab(df_model["cluster"], df_model[borough_col])
        st.dataframe(cross.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REGRESSION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Regression":
    st.markdown("## Multiple Regression Analysis")
    st.caption("Dependent variable: **log(price + 1)**. Regressors: listing features + one-hot encoded borough & room type.")

    with st.spinner("Fitting OLS model…"):
        df_encoded["log_price"] = np.log(df_encoded["price"] + 1)
        num_reg = ["minimum_nights", "number_of_reviews", "reviews_per_month",
                   "calculated_host_listings_count", "availability_365"]
        cat_reg = [c for c in df_encoded.columns if c.startswith("room_type_") or c.startswith("neighbourhood_group_")]
        all_reg = num_reg + cat_reg
        X = df_encoded[all_reg].copy().fillna(0).astype(float)
        y = df_encoded["log_price"].astype(float)
        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()

    # Model fit KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{model.rsquared:.4f}")
    c2.metric("Adj. R²", f"{model.rsquared_adj:.4f}")
    c3.metric("F-statistic", f"{model.fvalue:.2f}")
    c4.metric("Observations", f"{int(model.nobs):,}")

    st.markdown("---")
    tab1, tab2 = st.tabs(["Coefficients", "Diagnostics"])

    with tab1:
        st.markdown("<div class='section-header'>Regression Coefficients</div>", unsafe_allow_html=True)
        coef_df = pd.DataFrame({
            "Coefficient": model.params,
            "Std. Error": model.bse,
            "t-stat": model.tvalues,
            "p-value": model.pvalues,
            "CI Lower": model.conf_int()[0],
            "CI Upper": model.conf_int()[1],
        }).drop("const", errors="ignore")

        def color_pval(val):
            if val < 0.01: return "color: #00A699; font-weight: 600"
            if val < 0.05: return "color: #FC642D; font-weight: 600"
            return "color: #aaa"

        st.dataframe(
            coef_df.style
                .format({
                    "Coefficient": "{:.4f}", "Std. Error": "{:.4f}",
                    "t-stat": "{:.3f}", "p-value": "{:.4f}",
                    "CI Lower": "{:.4f}", "CI Upper": "{:.4f}"
                })
                .applymap(color_pval, subset=["p-value"]),
            use_container_width=True, height=420
        )
        st.caption("🟢 p < 0.01   🟠 p < 0.05   ⬜ p ≥ 0.05")

        # Top coefficients chart
        st.markdown("<div class='section-header'>Top 10 Coefficients by Magnitude</div>", unsafe_allow_html=True)
        top10 = coef_df["Coefficient"].abs().nlargest(10).index
        top_df = coef_df.loc[top10].sort_values("Coefficient")
        colors_bar = [AIRBNB_RED if v > 0 else "#484848" for v in top_df["Coefficient"]]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(top_df.index, top_df["Coefficient"], color=colors_bar, edgecolor="white")
        ax.axvline(0, color="#888", linewidth=0.8)
        ax.set_xlabel("Coefficient value")
        ax.grid(axis="x")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab2:
        st.markdown("<div class='section-header'>Residuals vs Fitted</div>", unsafe_allow_html=True)
        fitted = model.fittedvalues
        residuals = model.resid
        sample_idx = np.random.choice(len(fitted), min(3000, len(fitted)), replace=False)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].scatter(fitted.iloc[sample_idx], residuals.iloc[sample_idx],
                        alpha=0.3, s=10, color=AIRBNB_RED, edgecolors="none")
        axes[0].axhline(0, color="#888", linewidth=1)
        axes[0].set_xlabel("Fitted values")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Fitted", fontweight="bold", color=AIRBNB_DARK)
        axes[0].grid(True)

        axes[1].hist(residuals, bins=60, color="#484848", edgecolor="white", alpha=0.85)
        axes[1].set_xlabel("Residual")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Residual Distribution", fontweight="bold", color=AIRBNB_DARK)
        axes[1].grid(axis="y")

        fig.tight_layout(pad=2)
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MAP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Map":
    st.markdown("## Spatial Distribution")
    st.caption("A 3,000-listing sample plotted by geographic coordinates.")

    color_by = st.selectbox("Color listings by", ["Borough", "Room Type", "Price Range", "Cluster"])

    sample = df_f.sample(min(3000, len(df_f)), random_state=42).copy()
    # Merge cluster info
    if "cluster" in df_model.columns:
        cluster_info = df_model[["id", "cluster"]].drop_duplicates("id")
        sample = sample.merge(cluster_info, on="id", how="left")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#f0f0ea")
    fig.patch.set_facecolor("#fafaf8")

    if color_by == "Borough":
        groups = sample.groupby("neighbourhood_group")
        for i, (name, grp) in enumerate(groups):
            ax.scatter(grp["longitude"], grp["latitude"],
                       s=3, alpha=0.55, label=name, color=PALETTE[i % len(PALETTE)])
        ax.legend(title="Borough", fontsize=9, markerscale=3)

    elif color_by == "Room Type":
        groups = sample.groupby("room_type")
        for i, (name, grp) in enumerate(groups):
            ax.scatter(grp["longitude"], grp["latitude"],
                       s=3, alpha=0.55, label=name, color=PALETTE[i % len(PALETTE)])
        ax.legend(title="Room Type", fontsize=9, markerscale=3)

    elif color_by == "Price Range":
        bins = [0, 50, 100, 150, 200, 999]
        labels = ["$0-50", "$51-100", "$101-150", "$151-200", "$200+"]
        sample["price_bin"] = pd.cut(sample["price"], bins=bins, labels=labels)
        for i, label in enumerate(labels):
            grp = sample[sample["price_bin"] == label]
            ax.scatter(grp["longitude"], grp["latitude"],
                       s=3, alpha=0.55, label=label, color=PALETTE[i % len(PALETTE)])
        ax.legend(title="Price Range", fontsize=9, markerscale=3)

    elif color_by == "Cluster" and "cluster" in sample.columns:
        cluster_colors = [AIRBNB_RED, "#484848", "#00A699"]
        for i, color in enumerate(cluster_colors):
            grp = sample[sample["cluster"] == i]
            ax.scatter(grp["longitude"], grp["latitude"],
                       s=3, alpha=0.55, label=f"Cluster {i}", color=color)
        ax.legend(title="Cluster", fontsize=9, markerscale=3)
    else:
        ax.scatter(sample["longitude"], sample["latitude"], s=3, alpha=0.4, color=AIRBNB_RED)

    ax.set_xlabel("Longitude", fontsize=10)
    ax.set_ylabel("Latitude", fontsize=10)
    ax.set_title(f"Airbnb NYC Listings — by {color_by}", fontsize=13, fontweight="bold", color=AIRBNB_DARK)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("---")
    st.markdown("<div class='section-header'>Borough Stats</div>", unsafe_allow_html=True)
    geo_stats = df_f.groupby("neighbourhood_group").agg(
        Listings=("id", "count"),
        Avg_Price=("price", "mean"),
        Avg_Lat=("latitude", "mean"),
        Avg_Lon=("longitude", "mean")
    ).round(4)
    st.dataframe(geo_stats.style.format({"Avg_Price": "${:.2f}", "Listings": "{:,}"}), use_container_width=True)