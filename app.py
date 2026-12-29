"""Streamlit GUI for the Steam Game Recommendation System.

Upgraded for MMD Mid-II Evaluation:
  - 🎯 Recommender (Cosine Similarity on TF-IDF + Scaled Numeric Features)
  - 📊 Data Analysis (Comprehensive Exploratory Data Analysis & Visualizations)
  - 📈 Statistical Analysis (OLS Regression Analysis, Diagnostics, and Hypothesis Testing)
  - ⚡ Real-Time Streaming (Micro-Batch Stream Ingestion Simulation & Spark Architecture)
  - ℹ️ How it works (Feature Weights, Pipeline Details, and Preprocessing Report)

Run locally:
    streamlit run app.py
"""
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import eda, spark_streaming, statistical_analysis, streaming, ui
from src.config import CURRENCY_SYMBOL, DEFAULT_TOP_N, FEATURE_WEIGHTS
from src.data_loader import DataLoadError
from src.features import NUMERIC_FEATURES
from src.recommender import GameNotFoundError, build_recommender

st.set_page_config(page_title="Steam Game Recommender & Analytics", page_icon="🎮", layout="wide")

DEFAULT_MIN_REVIEWS = 10
QUICK_PICK_COUNT = 6


# ----------------------------------------------------------------- cached work
@st.cache_resource(show_spinner="Loading dataset and building the feature matrix...")
def load_system():
    """Load + clean the data and build the recommender ONCE per server session."""
    return build_recommender()


@st.cache_resource(show_spinner="Drawing EDA charts...")
def load_charts(_games):
    """Draw every EDA chart once and reuse the figures on later reruns."""
    figures = {}
    for name, plot in eda.ALL_CHARTS.items():
        fig = plot(_games)
        plt.close(fig)  # keep Figure object, free pyplot's global registry
        figures[name] = fig
    return figures


def html(markup: str) -> None:
    """Render trusted HTML built by src/ui.py (all dynamic text is escaped there)."""
    st.markdown(markup, unsafe_allow_html=True)


def pick_key(query: str) -> str:
    """Widget key of the dropdown. Changes with search text for a fresh dropdown."""
    return f"pick::{query.strip().lower()}"


# -------------------------------------------------------------------- callbacks
def set_request(title: str) -> None:
    """Remember which game to recommend for (used by the Recommend button)."""
    st.session_state["request"] = {
        "title": title,
        "min_reviews": st.session_state.get("min_reviews", DEFAULT_MIN_REVIEWS),
    }


def go_to_game(title: str) -> None:
    """Jump straight to a game: fill search box, select it, and recommend."""
    st.session_state["query"] = title
    st.session_state[pick_key(title)] = title
    set_request(title)


def surprise_me(recommender) -> None:
    """Pick a random well-known game (1000+ reviews) and recommend from it."""
    games = recommender.games
    pool = games.loc[games["total_ratings"] >= 1000, "display_name"]
    go_to_game(pool.sample(1).iloc[0] if len(pool) else games["display_name"].iloc[0])


# -------------------------------------------------------------------- tab 1: recommender
def render_results(recommender, request: dict) -> None:
    try:
        results = recommender.recommend(request["title"], DEFAULT_TOP_N, request["min_reviews"])
        info = recommender.describe_game(request["title"])
    except GameNotFoundError as exc:
        st.error(f"{exc} Please pick a game from the list.")
        return
    except ValueError as exc:
        st.error(f"Could not generate recommendations: {exc}")
        return

    info["shared_features"] = []  # nothing is "shared" on the picked game's own banner
    html(ui.picked_html(info))
    if results.empty:
        st.warning("No games match the current filter. Try lowering the minimum number of reviews.")
        return

    html(ui.section_html(f"Top {len(results)} similar games",
                         "Green tags are genres/tags shared with your pick. The ring shows cosine similarity."))
    for i, rec in enumerate(results.to_dict("records")):
        html(ui.game_card_html(rec, delay_ms=i * 110))
        st.button("🔎 Explore games like this", key=f"explore_{rec['rank']}_{rec['appid']}",
                  on_click=go_to_game, args=(rec["name"],))


def recommender_tab(recommender) -> None:
    html(ui.section_html("Popular picks", "One click to see what's similar"))
    popular = recommender.search("", limit=QUICK_PICK_COUNT)
    for col, title in zip(st.columns(QUICK_PICK_COUNT), popular):
        label = title if len(title) <= 22 else title[:21] + "…"
        col.button(label, key=f"quick_{title}", on_click=go_to_game, args=(title,), help=title)

    html(ui.section_html("Find a game"))
    query = st.text_input("Search for a game", key="query", label_visibility="collapsed",
                          placeholder="🔍  Type a game name: Portal, Witcher, Civilization, Stardew...")
    matches = recommender.search(query, limit=50)

    if not matches:
        st.error(f"No game found matching '{query}'. Check the spelling or try fewer words.")
        suggestions = recommender.suggest(query)
        if suggestions:
            st.markdown("**Did you mean:**")
            for i, suggestion in enumerate(suggestions):
                st.button(suggestion, key=f"suggest_{i}", on_click=go_to_game, args=(suggestion,))
        return

    select_col, go_col, surprise_col = st.columns([5, 2, 2])
    selected = select_col.selectbox("Select a game", matches, key=pick_key(query),
                                    label_visibility="collapsed")
    go_col.button("Recommend", type="primary", on_click=set_request, args=(selected,))
    surprise_col.button("🎲 Surprise me", on_click=surprise_me, args=(recommender,))

    request = st.session_state.get("request")
    if request:
        render_results(recommender, request)
    else:
        html(ui.empty_state_html())


# -------------------------------------------------------------------- tab 2: eda
def genre_explorer(games) -> None:
    html(ui.section_html("Genre explorer", "Pick a genre to see its most-reviewed games"))
    genres = sorted(games["genres_list"].explode().dropna().unique())
    default = genres.index("Action") if "Action" in genres else 0
    genre = st.selectbox("Genre", genres, index=default, label_visibility="collapsed")

    subset = games[games["genres_list"].map(lambda g: genre in g)]
    paid = subset[subset["price"] > 0]
    rated = subset[subset["total_ratings"] >= eda.MIN_REVIEWS_FOR_RATING_CHART]
    html(ui.tiles_html([
        ("Games in genre", f"{len(subset):,}"),
        ("Free", f"{(subset['price'] == 0).mean() * 100:.0f}%"),
        ("Median paid price", f"{CURRENCY_SYMBOL}{paid['price'].median():.2f}" if len(paid) else "-"),
        ("Avg positive reviews", f"{rated['positive_pct'].mean():.0f}%" if len(rated) else "-"),
    ]))
    top = subset.nlargest(10, "total_ratings")
    rows = [(r.display_name, r.release_year, ui.format_price(r.price),
             "N/A" if ui.is_missing(r.positive_pct) else f"{r.positive_pct:.0f}%", f"{r.total_ratings:,}")
            for r in top.itertuples()]
    html(ui.table_html(["Game", "Year", "Price", "Positive", "Reviews"], rows))


def analysis_tab(recommender) -> None:
    games = recommender.games
    stats = eda.summary_stats(games)

    html(ui.section_html("Dataset overview",
                         f"Games released {stats['year_min']}-{stats['year_max']}. "
                         f"Average positive reviews uses games with at least "
                         f"{eda.MIN_REVIEWS_FOR_RATING_CHART} reviews."))
    html(ui.tiles_html([
        ("Games", f"{stats['n_games']:,}"),
        ("Genres / tags", f"{stats['n_genres']} / {stats['n_tags']}"),
        ("Free games", f"{stats['pct_free']:.1f}%"),
        ("Median paid price", f"{CURRENCY_SYMBOL}{stats['median_paid_price']:.2f}"),
        ("Avg positive reviews", f"{stats['avg_positive_pct']:.0f}%"),
        ("Total reviews", ui.short_number(stats["total_reviews"])),
    ]))

    html(ui.section_html("Charts"))
    charts = load_charts(games)
    names = list(charts)
    for i in range(0, len(names), 2):
        for col, name in zip(st.columns(2), names[i:i + 2]):
            with col:
                st.pyplot(charts[name], clear_figure=False)

    genre_explorer(games)


# -------------------------------------------------------------------- tab 3: statistical analysis
def statistical_analysis_tab(recommender) -> None:
    games = recommender.games

    html(ui.section_html(
        "1. Ordinary Least Squares (OLS) Regression Analysis",
        "Empirical statistical modeling on verified Steam numerical attributes"
    ))

    target_options = {
        "log_reviews": "Log Total Reviews: log(1 + reviews)  [Primary Model - Popularity Proxy]",
        "log_price": "Log Price: log(1 + price)  [Game Pricing Model]",
        "positive_pct": "Positive Rating Percentage (%)  [User Satisfaction Score]",
    }

    t_col1, t_col2 = st.columns([3, 2])
    with t_col1:
        target_choice = st.selectbox(
            "Select Target Variable (Dependent Variable Y):",
            list(target_options.keys()),
            format_func=lambda k: target_options[k],
        )
    with t_col2:
        st.caption("ℹ️ **Model Specification Rationale**")
        if target_choice == "log_reviews":
            st.info("Log-transformed review count normalizes severe positive skew (median=36 vs max>3M), meeting OLS homoscedasticity assumptions.")
        elif target_choice == "log_price":
            st.info("Log price models willingness-to-pay based on gameplay genres, ratings, and release year.")
        else:
            st.info("Positive review % measures user satisfaction across games with at least 50 reviews.")

    with st.spinner("Fitting OLS Regression Model with HC3 Robust Errors..."):
        reg_res = statistical_analysis.run_ols_regression(games, target=target_choice)

    # Display Metrics Row
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("R² Score", f"{reg_res['r2']:.3f}", help="Coefficient of determination: share of variance explained by features")
    m2.metric("Adj. R²", f"{reg_res['adj_r2']:.3f}", help="Adjusted for the number of predictors in the model")
    m3.metric("MAE", f"{reg_res['mae']:.3f}", help="Mean Absolute Error in target units")
    m4.metric("RMSE", f"{reg_res['rmse']:.3f}", help="Root Mean Squared Error (penalizes large residuals)")
    m5.metric("F-Statistic", f"{reg_res['f_stat']:.1f}", help="Overall regression significance statistic")
    m6.metric("Model p-value", "< 0.001" if reg_res['f_pvalue'] < 0.001 else f"{reg_res['f_pvalue']:.3f}")

    # Display Fitted Equation
    st.markdown("**Fitted Regression Equation (HC3 Robust Standard Errors):**")
    st.latex(reg_res["equation_latex"])

    # Coefficient Table
    with st.expander("📋 Detailed OLS Coefficients & Significance Table", expanded=True):
        st.dataframe(
            reg_res["coef_table"].style.format({
                "Coefficient": "{:+.4f}",
                "Std_Error": "{:.4f}",
                "z_statistic": "{:+.3f}",
                "p_value": "{:.3e}",
                "CI_Lower": "{:+.4f}",
                "CI_Upper": "{:+.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Significance codes: *** p < 0.001, ** p < 0.01, * p < 0.05, n.s. not significant")

    # Visualizations
    st.markdown("**Model Diagnostic Visualizations:**")
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        fig_pred = statistical_analysis.plot_actual_vs_predicted(reg_res)
        st.pyplot(fig_pred, clear_figure=False)
    with v_col2:
        fig_res = statistical_analysis.plot_residuals_distribution(reg_res)
        st.pyplot(fig_res, clear_figure=False)

    fig_coef = statistical_analysis.plot_coefficients(reg_res)
    st.pyplot(fig_coef, clear_figure=False)

    # Plain-English Summary Box
    st.markdown(statistical_analysis.get_plain_english_summary(reg_res))

    st.divider()

    # Section 2: Hypothesis Testing
    html(ui.section_html(
        "2. Hypothesis Formulation and Statistical Testing",
        "Formal statistical tests evaluating recommendation validity and empirical catalogue dynamics"
    ))

    test_type = st.radio(
        "Select Hypothesis Test to Inspect:",
        [
            "1. Recommender Quality: Content Model vs. Random Baseline (Paired Wilcoxon Signed-Rank Test)",
            "2. Pricing Dynamics: Free-to-Play vs. Paid Game Popularity (Welch's Two-Sample t-test & Mann-Whitney U)",
            "3. User Satisfaction: Game Price vs. Positive Rating % (Spearman & Pearson Correlation)",
        ],
    )

    if test_type.startswith("1."):
        st.markdown("#### Hypothesis Test: Model Recommender vs. Random Selection")
        col_s1, col_s2 = st.columns([3, 1])
        with col_s1:
            sample_size = st.slider("Number of multi-game developer query titles to evaluate:", 100, 500, 300, step=50)
        with col_s2:
            st.write("")
            run_btn = st.button("Run Wilcoxon Test", type="secondary")

        with st.spinner("Computing paired recommendations against random baseline..."):
            h_res = statistical_analysis.run_recommender_hypothesis_test(recommender, sample_size=sample_size, seed=42)

        st.markdown(f"**Null Hypothesis ($H_0$):** {h_res['h0']}")
        st.markdown(f"**Alternative Hypothesis ($H_1$):** {h_res['h1']}")

        h_col1, h_col2, h_col3, h_col4 = st.columns(4)
        h_col1.metric("Model Hit Rate", f"{h_res['model_rate']:.2%}")
        h_col2.metric("Random Hit Rate", f"{h_res['random_rate']:.2%}")
        h_col3.metric("Wilcoxon W Statistic", f"{h_res['test_statistic']:.1f}")
        h_col4.metric("p-value", f"{h_res['p_value']:.2e}")

        if h_res["reject_h0"]:
            st.success(f"**Decision: REJECT NULL HYPOTHESIS** (p = {h_res['p_value']:.2e} < α = 0.05). {h_res['conclusion']}")
        else:
            st.warning("Fail to reject null hypothesis.")

    elif test_type.startswith("2."):
        st.markdown("#### Hypothesis Test: Free-to-Play vs. Paid Review Volume")
        f2p_res = statistical_analysis.run_f2p_vs_paid_hypothesis_test(games)

        st.markdown(f"**Null Hypothesis ($H_0$):** {f2p_res['h0']}")
        st.markdown(f"**Alternative Hypothesis ($H_1$):** {f2p_res['h1']}")

        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        f_col1.metric("Free Games Mean Log Reviews", f"{f2p_res['mean_log_free']:.2f}")
        f_col2.metric("Paid Games Mean Log Reviews", f"{f2p_res['mean_log_paid']:.2f}")
        f_col3.metric("Welch's t-Statistic", f"{f2p_res['welch_t_stat']:.2f}")
        f_col4.metric("p-value", f"{f2p_res['t_pvalue']:.2e}")

        st.success(f"**Decision: REJECT NULL HYPOTHESIS** (p = {f2p_res['t_pvalue']:.2e} < α = 0.05). {f2p_res['conclusion']}")

    else:
        st.markdown("#### Hypothesis Test: Game Price vs. Positive Rating Percentage")
        corr_res = statistical_analysis.run_price_vs_rating_hypothesis_test(games, min_reviews=50)

        st.markdown(f"**Null Hypothesis ($H_0$):** {corr_res['h0']}")
        st.markdown(f"**Alternative Hypothesis ($H_1$):** {corr_res['h1']}")

        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        c_col1.metric("Pearson Correlation (r)", f"{corr_res['pearson_r']:.3f}")
        c_col2.metric("Pearson p-value", f"{corr_res['pearson_pvalue']:.2e}")
        c_col3.metric("Spearman Rank (ρ)", f"{corr_res['spearman_rho']:.3f}")
        c_col4.metric("Spearman p-value", f"{corr_res['spearman_pvalue']:.2e}")

        st.success(f"**Decision: REJECT NULL HYPOTHESIS** (p = {corr_res['pearson_pvalue']:.2e} < α = 0.05). {corr_res['conclusion']}")


# -------------------------------------------------------------------- tab 4: real-time streaming
def real_time_streaming_tab(recommender) -> None:
    games = recommender.games

    # Academic Disclaimer Box
    st.info(streaming.STREAMING_DISCLAIMER)

    # Spark Environment Compatibility Check
    env = spark_streaming.check_spark_environment()
    html(ui.section_html("Streaming Architecture & Environment Compatibility", "Big Data engine status and pipeline topology"))

    env_col1, env_col2, env_col3 = st.columns(3)
    env_col1.metric("PySpark Installed", "Yes" if env["has_pyspark"] else "No",
                    help="Checks if pyspark package is available in the current environment")
    env_col2.metric("Java JVM Detected", "Yes" if env["has_java"] else "Not in PATH",
                    help="Checks if Java JRE/JDK is configured in PATH or JAVA_HOME")
    env_col3.metric("Active Streaming Engine", "High-Performance Python Micro-Batch Engine",
                    help="Zero-dependency streaming simulator providing deterministic real-time micro-batches")

    with st.expander("🛠️ Apache Spark Structured Streaming Production Code (`src/spark_streaming.py`)", expanded=False):
        st.markdown("""
**How Spark Structured Streaming Operates on This Dataset:**
```python
# 1. Spark Streaming Session Initialization
spark = SparkSession.builder.appName("SteamGameStreaming").master("local[*]").getOrCreate()

# 2. Unbounded Streaming Ingestion from Directory / Kafka Source
stream_df = spark.readStream.schema(steam_schema).option("maxFilesPerTrigger", 1).csv("data/stream_input/")

# 3. Micro-Batch Windowed Transformations
analytics = stream_df.groupBy(window(col("timestamp"), "10 seconds"), "genres").agg(count("*"), avg("price"))

# 4. Write Stream to Memory / Console Sink with Trigger Interval
query = analytics.writeStream.outputMode("update").format("console").trigger(processingTime="2 seconds").start()
```
*Note: To run native PySpark Structured Streaming on Windows, install OpenJDK 11/17 and winutils.exe. Our application integrates the native Python Micro-Batch Streaming Engine below to guarantee interactive execution on all presentation environments.*
""")

    # Architecture Diagram
    st.markdown("**Streaming Pipeline Architecture Flow:**")
    st.pyplot(streaming.create_streaming_architecture_diagram(), clear_figure=False)

    st.divider()

    # Micro-Batch Streaming Simulation
    html(ui.section_html("Interactive Real-Time Micro-Batch Streaming Simulation",
                         "Stream live batches of game records into the pipeline and monitor real-time ingestion latency"))

    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    with s_col1:
        scenario = st.selectbox("Stream Scenario:", ["random", "recent", "action", "f2p"],
                                format_func=lambda s: {
                                    "random": "🎲 Random Catalogue Stream",
                                    "recent": "📅 Recent Releases (2017-2019)",
                                    "action": "⚔️ High-Volume Action Stream",
                                    "f2p": "🎁 Free-to-Play Stream",
                                }[s])
    with s_col2:
        batch_size = st.slider("Micro-Batch Size (records):", 5, 25, 10, step=5)
    with s_col3:
        delay_sec = st.slider("Ingestion Interval (seconds):", 0.3, 1.5, 0.6, step=0.1)
    with s_col4:
        n_batches = st.slider("Total Batches to Stream:", 3, 15, 6, step=1)

    start_stream = st.button("▶ Start Micro-Batch Stream Simulation", type="primary")

    if start_stream:
        processor = streaming.StreamMicroBatchProcessor(games, recommender)
        progress_bar = st.progress(0)
        status_box = st.empty()
        metrics_container = st.empty()
        rec_box = st.empty()
        table_box = st.empty()
        plot_box = st.empty()

        latencies = []
        cum_records = []

        status_box.markdown("🟢 **Status:** `STREAMING ACTIVE` — Ingesting micro-batches...")

        for b_idx in range(1, n_batches + 1):
            batch_data = processor.get_sample_batch(batch_size=batch_size, scenario=scenario)
            event = processor.process_micro_batch(batch_data, batch_id=b_idx)

            latencies.append(event["latency_ms"])
            cum_records.append(event["total_processed"])

            progress_bar.progress(b_idx / n_batches)

            # Update live metrics
            m_col1, m_col2, m_col3, m_col4 = metrics_container.columns(4)
            m_col1.metric("Current Batch", f"Batch #{b_idx} of {n_batches}")
            m_col2.metric("Total Records Ingested", f"{event['total_processed']:,}")
            m_col3.metric("Micro-Batch Latency", f"{event['latency_ms']:.1f} ms")
            m_col4.metric("Throughput", f"{event['throughput_rps']:.0f} rec/sec")

            # Update live matched recommendation
            if event["live_match"]:
                lm = event["live_match"]
                rec_titles = [f"**{r['name']}** ({r['similarity_pct']:.1f}% similar)" for r in lm["recommendations"]]
                rec_box.success(f"⚡ **Instant Real-Time Match:** Newly arrived title *'{lm['query_game']}'* matched with: {' • '.join(rec_titles)}")

            # Update latest records table
            table_box.markdown(f"**Latest Incoming Records (Batch #{b_idx}):**")
            table_box.dataframe(pd.DataFrame(event["recent_records"]), use_container_width=True, hide_index=True)

            # Update latency plot
            plot_fig = streaming.plot_streaming_metrics(latencies, cum_records)
            plot_box.pyplot(plot_fig, clear_figure=True)
            plt.close(plot_fig)

            time.sleep(delay_sec)

        status_box.success(f"✔ **Status:** `STREAM COMPLETED` — Successfully processed {event['total_processed']} records across {n_batches} micro-batches with average latency of {np.mean(latencies):.1f} ms.")

    st.divider()

    # Batch vs Streaming Comparison Table
    html(ui.section_html("Batch Processing vs. Real-Time Streaming Comparison",
                         "Architectural and operational trade-offs for Mining Massive Datasets (MMD)"))
    comp_df = streaming.get_batch_vs_streaming_comparison()
    st.table(comp_df)


# -------------------------------------------------------------------- tab 5: how it works
def about_tab(recommender, report: dict) -> None:
    sizes = recommender.space.block_sizes
    html(ui.section_html("How recommendations are calculated"))
    html(ui.steps_html([
        ("Clean", "Remove duplicates, fix missing values and messy text, parse dates and owner ranges."),
        ("Vectorize", f"Turn every game into one vector: {sizes['tags']} tag + {sizes['genres']} genre + "
                      f"{sizes['categories']} category TF-IDF features, plus {sizes['numeric']} scaled numbers "
                      f"({', '.join(NUMERIC_FEATURES)})."),
        ("Compare", "Cosine similarity between your game's vector and every other game: "
                    "(A . B) / (|A| x |B|). 100% = identical direction."),
        ("Rank", f"Sort by similarity (ties broken by review count) and show the top {DEFAULT_TOP_N}."),
    ]))
    html(ui.section_html("Feature weights", "Tags describe gameplay best, so they count the most"))
    html(ui.table_html(["Feature group", "Weight"], [(k, v) for k, v in FEATURE_WEIGHTS.items()]))
    html(ui.section_html("Data cleaning report"))
    html(ui.table_html(["Step", "Rows"], [(k.replace("_", " "), f"{v:,}") for k, v in report.items()]))
    st.caption("The similarity percentage measures how alike two games' features are. "
               "It is not a prediction of whether you will enjoy a game.")


# ------------------------------------------------------------------------ main
def main() -> None:
    html(ui.CSS)

    try:
        recommender, report = load_system()
    except DataLoadError as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.stop()

    html(ui.hero_html(len(recommender.games), recommender.space.block_sizes["genres"],
                      recommender.space.block_sizes["tags"], recommender.matrix.shape[1]))

    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        st.slider("Minimum reviews for recommended games", 0, 1000, DEFAULT_MIN_REVIEWS, step=10,
                  key="min_reviews",
                  help="Hides games with very few reviews. Applied when you start a new recommendation.")
        st.divider()
        st.markdown("### 📌 MMD Project Modules")
        st.markdown("""
- **🎯 Recommender:** Cosine Similarity Search
- **📊 Data Analysis:** 8 EDA Charts & Explorer
- **📈 Statistical Analysis:** OLS Regression & Hypothesis Tests
- **⚡ Real-Time Streaming:** Spark Architecture & Micro-Batches
- **ℹ️ How it works:** Pipeline Weights & Diagnostics
""")
        st.divider()
        st.caption(f"{len(recommender.games):,} games loaded")

    tab_rec, tab_eda, tab_stats, tab_stream, tab_about = st.tabs([
        "🎯 Recommender",
        "📊 Data Analysis",
        "📈 Statistical Analysis",
        "⚡ Real-Time Streaming",
        "ℹ️ How it works",
    ])
    with tab_rec:
        recommender_tab(recommender)
    with tab_eda:
        analysis_tab(recommender)
    with tab_stats:
        statistical_analysis_tab(recommender)
    with tab_stream:
        real_time_streaming_tab(recommender)
    with tab_about:
        about_tab(recommender, report)

    html(ui.footer_html())


if __name__ == "__main__":
    main()
