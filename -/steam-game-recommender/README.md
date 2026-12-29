# Steam Game Recommendation & Massive Dataset Mining System

An end-to-end Mining Massive Datasets (MMD) platform analyzing **27,075 Steam games**. It pairs a content-based recommendation system (TF-IDF vectorization & Cosine Similarity) with two major data-mining modules: **Statistical Analysis (OLS Regression & Hypothesis Testing)** and **Real-Time Data Processing (Apache Spark Structured Streaming Architecture & Micro-Batch Simulation)**.

> **Integrity Guarantee:** Every recommendation, regression coefficient, test statistic, and micro-batch stream is **calculated dynamically from the actual 27,075-game dataset**. Nothing is fabricated or static.

---

## 📑 Table of Contents
1. [Project Overview & Key Upgrades](#project-overview--key-upgrades)
2. [Architecture & System Modules](#architecture--system-modules)
3. [Module 1: Content-Based Recommender System](#module-1-content-based-recommender-system)
4. [Module 2: Exploratory Data Analysis (EDA)](#module-2-exploratory-data-analysis-eda)
5. [Module 3: Statistical Analysis & Hypothesis Testing](#module-3-statistical-analysis--hypothesis-testing)
6. [Module 4: Real-Time Data Processing & Spark Streaming](#module-4-real-time-data-processing--spark-streaming)
7. [Batch Processing vs. Real-Time Streaming Comparison](#batch-processing-vs-real-time-streaming-comparison)
8. [Dataset Attributes](#dataset-attributes)
9. [Installation & Setup](#installation--setup)
10. [Running the Application](#running-the-application)
11. [Running the Automated Test Suite (60 Tests)](#running-the-automated-test-suite-60-tests)
12. [College Evaluation & Viva Demonstration Guide](#college-evaluation--viva-demonstration-guide)
13. [Project Directory Structure](#project-directory-structure)

---

## 🚀 Project Overview & Key Upgrades
This project fulfills the B.Tech IV-I Mining Massive Datasets (MMD) requirements:
- **Baseline Recommender:** Exact Title Search, TF-IDF feature space (401 dimensions), Cosine Similarity, and dynamic Top-5 recommendations.
- **Statistical Analysis Module (NEW):**
  - Ordinary Least Squares (OLS) Regression with HC3 heteroscedasticity-robust standard errors.
  - Target variable selection: Log Total Reviews, Log Price, and Positive Rating %.
  - Complete metrics: $R^2$, Adjusted $R^2$, MAE, RMSE, $F$-statistic, and $p$-value.
  - Three diagnostic visualizations: Actual vs. Predicted (with 45° reference line), Residuals Distribution (with theoretical normal curve), and Predictor Effect Sizes (with 95% confidence intervals).
  - Formal hypothesis formulation ($H_0, H_1$), statistical testing (Wilcoxon Signed-Rank, Welch's $t$-test, Mann-Whitney $U$, Spearman Rank, Pearson $r$), and plain-English presentation takeaways.
- **Real-Time Data Processing Module (NEW):**
  - Production Apache Spark Structured Streaming architecture (`src/spark_streaming.py`) with StructType schema, streaming triggers, and windowed aggregations.
  - High-performance native Python Micro-Batch Streaming Engine (`src/streaming.py`) executing interactive micro-batch ingestion directly inside the Streamlit GUI.
  - Real-time stream metrics: processing latency (ms), records processed, throughput (rec/sec), latest incoming records table, and live similarity matching for newly ingested titles.
  - Architectural pipeline diagram and comprehensive Batch vs. Streaming comparison table.
  - Academic disclaimer identifying micro-batch simulation on verified historical data.

---

## 🏗️ Architecture & System Modules

```
                                 ┌────────────────────────────────────────┐
                                 │     data/steam.csv (27,075 games)      │
                                 └───────────────────┬────────────────────┘
                                                     │
                                                     ▼
                                 ┌────────────────────────────────────────┐
                                 │       src/preprocessing.py             │
                                 │ (clean, trim, handle nulls, derive)    │
                                 └───────────┬────────────────┬───────────┘
                                             │                │
                      ┌──────────────────────┘                └──────────────────────┐
                      ▼                                                              ▼
        ┌────────────────────────────┐                                 ┌────────────────────────────┐
        │      src/features.py       │                                 │ src/statistical_analysis.py│
        │ TF-IDF (Tags, Genres, Cat) │                                 │ OLS Regression (R², MAE)   │
        │ + Scaled Numerical Vectors │                                 │ Hypothesis Testing (p-val) │
        └─────────────┬──────────────┘                                 └────────────────────────────┘
                      ▼                                                              │
        ┌────────────────────────────┐                                               │
        │    src/recommender.py      │◄──────────────────────────────────────────────┤
        │ Cosine Similarity Ranking  │                                               │
        └─────────────┬──────────────┘                                               │
                      ▼                                                              ▼
        ┌───────────────────────────────────────────────────────────────────────────────────────────┐
        │                              Streamlit Web Application (app.py)                           │
        │   [🎯 Recommender]   [📊 EDA]   [📈 Statistical Analysis]   [⚡ Real-Time Streaming]   [ℹ️ About]│
        └─────────────────────────────────────────────▲─────────────────────────────────────────────┘
                                                      │
                                                      │ Micro-Batch Ingestion
                                        ┌─────────────┴─────────────┐
                                        │      src/streaming.py     │
                                        │   & src/spark_streaming.py│
                                        └───────────────────────────┘
```

---

## 🎯 Module 1: Content-Based Recommender System
- **Feature Matrix:** 27,075 games $\times$ 401 features (339 SteamSpy tags, 29 broad genres, 29 categories, and 4 scaled numerical attributes: log price, smoothed positive ratio, log review count, release year).
- **Weights:** Tags (1.0), Genres (0.7), Categories (0.4), Numeric (0.25).
- **Algorithm:**
  $$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
- **Query Complexity:** $O(N \times F)$ using SciPy sparse matrix operations, producing recommendations in under 15 milliseconds.

---

## 📊 Module 2: Exploratory Data Analysis (EDA)
Eight publication-quality Matplotlib figures matching the dark Steam theme (`#111a2b`):
1. Top 15 Genres Distribution
2. Top 15 SteamSpy Tags Distribution
3. Price Distribution of Paid Games (with median annotation)
4. Positive Review % Distribution ($\ge 50$ reviews)
5. Review Counts Distribution (Log scale)
6. Games Released per Year (1997–2019)
7. Estimated Owners Distribution (Range breakdown)
8. Median Paid Price by Genre

---

## 📈 Module 3: Statistical Analysis & Hypothesis Testing

### 1. Ordinary Least Squares (OLS) Regression
- **Primary Model Specification:**
  $$\log(1 + \text{reviews}) = \beta_0 + \beta_1 \log(1 + \text{price}) + \beta_2 \text{positive\_ratio} + \beta_3 (\text{year} - \bar{\text{year}}) + \sum_{g} \beta_g \text{Genre}_g + \varepsilon$$
- **Metrics on Actual Steam Dataset (N = 27,075):**
  - **$R^2$ Score:** **0.329** (32.9% of review volume variance explained by metadata)
  - **Adjusted $R^2$:** **0.329**
  - **Mean Absolute Error (MAE):** **1.340 log-units**
  - **Root Mean Squared Error (RMSE):** **1.706 log-units**
  - **$F$-Statistic:** **1,156.0** ($p < 0.001$, statistically significant overall model)
- **Key Predictor Findings:**
  - `Free to Play (+2.68, p < 0.001)`: Free games accumulate the highest review attention.
  - `Positive Ratio (+0.70, p < 0.001)`: Higher satisfaction directly correlates with greater engagement.
  - `Log Price (+0.59, p < 0.001)`: Established paid titles receive more substantive reviews than shovelware.
  - `Release Year (-0.42, p < 0.001)`: Older titles have had longer store presence to accumulate reviews.

### 2. Hypothesis Formulation & Testing
The system executes three empirical tests from the real dataset:

1. **Recommender Validity vs. Random Baseline (Report Section 8):**
   - $H_0$: Model same-developer hit rate $\le$ Random selection hit rate ($p_{\text{model}} \le p_{\text{random}}$).
   - $H_1$: Model same-developer hit rate $>$ Random selection hit rate ($p_{\text{model}} > p_{\text{random}}$).
   - Test: **Paired Wilcoxon Signed-Rank Test**.
   - Result: Model hit rate = **10.00%**, Random hit rate = **0.07%**, $W = 5625.0$, $p = 1.51 \times 10^{-15}$.
   - Decision: **Reject $H_0$** at $\alpha = 0.05$. Strong empirical proof of non-random ranking.

2. **Free-to-Play vs. Paid Review Volume:**
   - $H_0$: Mean review volume of Free games = Paid games ($\mu_{\text{free}} = \mu_{\text{paid}}$).
   - $H_1$: Mean review volume of Free games $\ne$ Paid games ($\mu_{\text{free}} \ne \mu_{\text{paid}}$).
   - Tests: **Welch's Two-Sample $t$-test** ($t = 22.17, p = 4.09 \times 10^{-101}$) & **Mann-Whitney $U$ test** ($p = 9.32 \times 10^{-113}$).
   - Decision: **Reject $H_0$** at $\alpha = 0.05$. Effect size Cohen's $d = 0.47$.

3. **Game Price vs. Positive Rating Percentage:**
   - $H_0$: Correlation between price and positive percentage is zero ($\rho = 0$).
   - $H_1$: Correlation is significantly different from zero ($\rho \ne 0$).
   - Tests: **Pearson $r = 0.109$** ($p = 1.31 \times 10^{-32}$) & **Spearman $\rho = 0.156$** ($p = 6.85 \times 10^{-65}$).
   - Decision: **Reject $H_0$** at $\alpha = 0.05$. Weak positive, statistically significant correlation.

---

## ⚡ Module 4: Real-Time Data Processing & Spark Streaming

### 1. Big Data Architecture
- **Production Spark Script (`src/spark_streaming.py`):**
  - Defines explicit `StructType` schema for incoming game events.
  - Implements `spark.readStream` with `maxFilesPerTrigger` option.
  - Applies streaming transformations, array splitting, and sliding window aggregations.
  - Directs stream to memory/console sink with `.outputMode("update")`.
- **Host Compatibility Detection:**
  - Inspects whether PySpark and a Java Virtual Machine (JRE/JDK) are available in the local environment.
  - Displays environment diagnostic badge in the UI.

### 2. Interactive Micro-Batch Simulation (`src/streaming.py`)
- Streams game records from the 27,075-game dataset in configurable micro-batches (e.g., 5 to 25 games/batch).
- Dynamic real-time metrics updated live in the Streamlit interface:
  - Micro-batch processing latency (typically **8–15 ms** per batch)
  - Processing throughput (**300–800 records/sec**)
  - Cumulative records processed counter
  - Latest incoming records table (title, price, ratings, genres)
  - **Instant Real-Time Recommender Match:** Computes immediate similarity search for newly arrived game records.
  - Dynamic Matplotlib latency and cumulative throughput graphs.

---

## ⚖️ Batch Processing vs. Real-Time Streaming Comparison

| Comparison Dimension | Traditional Batch Processing | Real-Time Stream Processing | Relevance to Steam Recommendation System |
|---|---|---|---|
| **Data Horizon** | Bounded, static snapshot (e.g. 27,075 CSV rows loaded once). | Unbounded, continuous stream (games arriving dynamically as released). | Critical for continuous store updates and flash sales. |
| **Ingestion Latency** | High (minutes to hours); scheduled daily or weekly rebuilds. | Low (sub-second or few seconds via micro-batches). | Allows newly launched games to be recommended within seconds. |
| **Computation Model** | Static matrix generation ($27,075 \times 401$) computed at startup. | Incremental vector updates, sliding window aggregations, live matching. | Saves compute by updating only new vectors rather than full matrix. |
| **Resource Usage** | Periodic massive spikes in CPU/RAM during full rebuilds. | Steady, predictable resource consumption over micro-batches. | Prevents store slowdowns during peak catalogue updates. |
| **Fault Tolerance** | Job failure requires restarting the entire batch from zero. | Stateful checkpoints and offset replay (Spark Structured Streaming). | Guarantees exactly-once stream processing and recovery. |
| **Recommender Role** | Global similarity indexing and historical catalogue discovery. | Dynamic price changes, live review reaction, instant new release matching. | Combines historical depth with real-time freshness. |

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.9+ (compatible with Python 3.9, 3.10, 3.11, 3.12, 3.13, 3.14)
- Pip package manager

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
*Packages installed: `streamlit`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `statsmodels`.*

---

## 🚀 Running the Application

Launch the interactive web application from the project root:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running the Automated Test Suite (60 Tests)

Execute all unit and integration tests across data loader, preprocessing, recommender, UI, regression, and streaming:
```powershell
python -m unittest discover -s tests -t . -v
```
All **60 tests** run and pass in ~5 seconds.

---

## 🎓 College Evaluation & Viva Demonstration Guide

When presenting to faculty and evaluators, demonstrate the system in 5 structured steps:

### Step 1: Baseline Recommender (Tab 1: 🎯 Recommender)
1. Click **"Popular picks"** (e.g. *Portal 2* or *Dota 2*), or type a search query.
2. Point out:
   - Match score ring displaying cosine similarity (e.g., 77.9%).
   - Glowing green pills representing shared gameplay tags and genres.
   - Self-exclusion guarantee (the query game is never recommended to itself).

### Step 2: Exploratory Data Analysis (Tab 2: 📊 Data Analysis)
1. Show the 8 Matplotlib charts and the headline metrics.
2. Open the **Genre Explorer** and select *Action* or *RPG* to show real-time sub-filtering.

### Step 3: Statistical Analysis Demonstration (Tab 3: 📈 Statistical Analysis)
1. Show the **OLS Regression Model**:
   - Point to $R^2 = 0.329$ (explaining ~33% of variance in review popularity).
   - Point to $MAE = 1.34$ and $RMSE = 1.71$.
   - Point to the LaTeX regression equation rendered directly on screen.
   - Show the **Actual vs. Predicted** scatter plot with the 45° ideal line and the **Residuals Distribution** plot.
2. Select **Hypothesis Test 1 (Recommender Quality)**:
   - Click "Run Wilcoxon Test".
   - Explain: *"We formulated $H_0$ that our content recommender does no better than random guessing. Our Wilcoxon Signed-Rank test yielded $p = 1.51 \times 10^{-15} < 0.05$, rejecting $H_0$ with a 10.00% same-developer hit rate vs 0.07% for random selection."*
3. Show **Hypothesis Test 2 (Free vs Paid)**:
   - Point to Welch's $t = 22.17, p < 0.001$, proving Free-to-Play games receive significantly higher review volume.

### Step 4: Real-Time Streaming Demonstration (Tab 4: ⚡ Real-Time Streaming)
1. Point to the **Pipeline Architecture Diagram** showing: Data Source $\rightarrow$ Streaming Engine $\rightarrow$ Ingestion/Processing $\rightarrow$ Output Sinks.
2. Configure micro-batch simulation:
   - Select Scenario: *Recent Releases (2017–2019)*.
   - Batch size: 10 records. Delay: 0.6 seconds.
3. Click **"▶ Start Micro-Batch Stream Simulation"**:
   - Watch the live progress bar and latency counter update in real time (~10 ms latency).
   - Point to the **"⚡ Instant Real-Time Match"** alert: explain how the system performs dynamic cosine matching the instant a new game arrives in the stream.
   - Point to the live Latency and Throughput graphs updating with each batch.
4. Review the **Batch vs. Streaming Comparison Table** to answer theoretical questions on Big Data stream processing.

### Step 5: Test Suite Verification
Open a terminal and run `python -m unittest discover -s tests -t . -v` to prove all 60 tests pass on the real dataset.

---

## 📁 Project Directory Structure
```
steam-game-recommender/
├── app.py                         # Upgraded Streamlit GUI (5 interactive tabs)
├── requirements.txt               # Dependencies (including statsmodels)
├── README.md                      # Comprehensive project documentation
├── LICENSE                        # MIT License
├── data/
│   ├── steam.csv                  # 27,075 Steam game records
│   └── README.md                  # Dataset notes and provenance
├── src/
│   ├── config.py                  # Paths, constants, feature weights
│   ├── data_loader.py             # CSV loading and column schema validation
│   ├── preprocessing.py           # Cleaning, derived columns, unique display labels
│   ├── features.py                # Sparse TF-IDF & scaled numerical feature space
│   ├── recommender.py             # Cosine similarity search engine
│   ├── eda.py                     # 8 Matplotlib charts & headline summaries
│   ├── statistical_analysis.py    # NEW: OLS regression, metrics, diagnostics, hypothesis tests
│   ├── spark_streaming.py         # NEW: Apache Spark Structured Streaming architecture & code
│   ├── streaming.py               # NEW: High-performance micro-batch streaming engine & plots
│   ├── evaluation.py              # Baseline same-developer proxy evaluation
│   └── ui.py                      # Steam-themed dark UI components & HTML cards
├── tests/
│   ├── test_pipeline.py           # 30 tests: loader, preprocessing, recommender, EDA
│   ├── test_ui.py                 # 15 tests: UI escaping, formatting, and components
│   ├── test_statistical_analysis.py # 8 tests: OLS regression, metrics, plots, hypothesis tests
│   └── test_streaming.py          # 7 tests: Spark env, micro-batch processor, architecture
└── .streamlit/
    └── config.toml                # Dark theme configuration
```
