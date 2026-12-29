"""Real-Time Data Processing & Micro-Batch Streaming Module for Steam Games.

Simulates and executes streaming ingestion of game metadata records in micro-batches,
modeling real-time catalogue updates, live metric tracking, and dynamic recommendation matching.
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dark theme palette
CARD = "#111a2b"
TEXT = "#e6edf5"
MUTED = "#8fa3bd"
GRID = "#243247"
BLUE = "#66c0f4"
GREEN = "#5ee6b0"
PURPLE = "#a78bfa"
WARN = "#ff6b6b"
AMBER = "#f5c542"

STREAMING_DISCLAIMER = (
    "SIMULATION NOTICE: This module executes real-time micro-batch data processing "
    "by streaming records sampled from the verified 27,075 Steam Games Dataset. "
    "It demonstrates Apache Spark Structured Streaming design patterns (micro-batch ingestion, "
    "windowed aggregations, and sub-second latency tracking) in a controlled, reproducible "
    "academic environment rather than an unauthorized live Steam web scraper."
)


class StreamMicroBatchProcessor:
    """Simulates real-time ingestion, preprocessing, and matching on micro-batches of games."""

    def __init__(self, games_df: pd.DataFrame, recommender: Optional[Any] = None):
        self.games_df = games_df.copy()
        self.recommender = recommender
        self.reset()

    def reset(self) -> None:
        """Reset internal streaming metrics state."""
        self.total_records_processed = 0
        self.total_batches_processed = 0
        self.total_processing_time_sec = 0.0
        self.genre_counts: Dict[str, int] = {}
        self.price_history: List[float] = []
        self.rating_history: List[float] = []
        self.batch_latencies_ms: List[float] = []
        self.batch_timestamps: List[str] = []
        self.recent_records: List[Dict[str, Any]] = []

    def get_sample_batch(
        self,
        batch_size: int = 10,
        scenario: str = "random",
        rng: Optional[np.random.Generator] = None,
    ) -> pd.DataFrame:
        """Retrieve a micro-batch of records based on simulation scenario."""
        if rng is None:
            rng = np.random.default_rng()

        if scenario == "recent":
            # Filter for recent releases (2017 - 2019)
            pool = self.games_df[self.games_df["release_year"] >= 2017]
            if len(pool) < batch_size:
                pool = self.games_df
        elif scenario == "action":
            # Games with Action genre
            pool = self.games_df[self.games_df["genres_list"].apply(lambda g: "Action" in g if isinstance(g, list) else False)]
        elif scenario == "f2p":
            # Free to play games
            pool = self.games_df[self.games_df["price"] == 0]
        else:
            pool = self.games_df

        idx = rng.choice(len(pool), size=min(batch_size, len(pool)), replace=False)
        return pool.iloc[idx].copy()

    def process_micro_batch(self, batch_df: pd.DataFrame, batch_id: int) -> Dict[str, Any]:
        """Execute stream processing on an incoming micro-batch."""
        t_start = time.perf_counter()

        n_records = len(batch_df)
        self.total_records_processed += n_records
        self.total_batches_processed += 1

        # Real-time stream transformations:
        # 1. Update running price and rating statistics
        prices = batch_df["price"].tolist()
        ratings = batch_df.loc[batch_df["total_ratings"] >= 10, "positive_pct"].dropna().tolist()

        self.price_history.extend(prices)
        self.rating_history.extend(ratings)

        # 2. Update streaming genre distribution
        for genres in batch_df["genres_list"]:
            if isinstance(genres, list):
                for g in genres:
                    self.genre_counts[g] = self.genre_counts.get(g, 0) + 1

        # 3. Dynamic Real-Time Recommendation matching for one title in the batch
        live_rec = None
        if self.recommender is not None and not batch_df.empty:
            sample_game = batch_df.iloc[0]["display_name"]
            try:
                rec_df = self.recommender.recommend(sample_game, top_n=3, min_reviews=0)
                live_rec = {
                    "query_game": sample_game,
                    "recommendations": rec_df[["name", "similarity_pct", "developer"]].to_dict("records"),
                }
            except Exception:
                live_rec = None

        t_elapsed = time.perf_counter() - t_start
        latency_ms = max(0.5, t_elapsed * 1000.0)  # at least 0.5ms representation
        self.total_processing_time_sec += t_elapsed
        self.batch_latencies_ms.append(latency_ms)

        now_str = datetime.now().strftime("%H:%M:%S")
        self.batch_timestamps.append(now_str)

        # Retain last incoming batch records for display
        simplified_records = []
        for r in batch_df.itertuples():
            simplified_records.append({
                "appid": int(r.appid),
                "name": str(r.name),
                "developer": str(r.developer),
                "price": float(r.price),
                "reviews": int(r.total_ratings),
                "positive_pct": None if pd.isna(r.positive_pct) else float(r.positive_pct),
                "genres": ", ".join(r.genres_list[:3]) if isinstance(r.genres_list, list) else "",
            })
        self.recent_records = simplified_records

        running_avg_price = float(np.mean(self.price_history)) if self.price_history else 0.0
        running_avg_rating = float(np.mean(self.rating_history)) if self.rating_history else 0.0
        top_genres = sorted(self.genre_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        throughput_rps = n_records / max(0.001, t_elapsed)

        return {
            "batch_id": batch_id,
            "timestamp": now_str,
            "records_in_batch": n_records,
            "total_processed": self.total_records_processed,
            "latency_ms": latency_ms,
            "throughput_rps": throughput_rps,
            "running_avg_price": running_avg_price,
            "running_avg_rating": running_avg_rating,
            "top_genres": top_genres,
            "recent_records": simplified_records,
            "live_match": live_rec,
            "status": "PROCESSED",
        }


# ==============================================================================
# VISUALIZATIONS & ARCHITECTURE DIAGRAMS
# ==============================================================================
def create_streaming_architecture_diagram() -> plt.Figure:
    """Generate high-resolution architecture diagram showing the streaming pipeline."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    ax.set_title(
        "Real-Time Stream Processing & Ingestion Architecture",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=14,
    )

    nodes = [
        ("Data Source", "Steam Catalogue\nEvent Stream\n(27,075 records)", 1.2, BLUE),
        ("Streaming Engine", "Apache Spark /\nMicro-Batch\nStreaming Engine", 4.0, PURPLE),
        ("Processing Stage", "Schema Enforcement\nDynamic Vectorizer\nWindow Aggregation", 6.8, GREEN),
        ("Output Sinks", "Live Dashboard\nInstant Recommender\nFeature Store", 9.6, BLUE),
    ]

    bw, bh = 2.1, 1.8
    for title, desc, x, col in nodes:
        rect = mpatches.FancyBboxPatch(
            (x - bw / 2, 1.1),
            bw,
            bh,
            boxstyle="round,pad=0.12",
            linewidth=1.8,
            edgecolor=col,
            facecolor="#0f1829",
        )
        ax.add_patch(rect)
        ax.text(x, 2.35, title, ha="center", va="center", color=col, fontsize=10, fontweight="bold")
        ax.text(x, 1.65, desc, ha="center", va="center", color=TEXT, fontsize=8.2, multialignment="center")

    # Connect nodes with styled arrows
    for i in range(len(nodes) - 1):
        x1 = nodes[i][2] + bw / 2
        x2 = nodes[i + 1][2] - bw / 2
        ax.annotate(
            "",
            xy=(x2, 2.0),
            xytext=(x1, 2.0),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=2.0),
        )
        ax.text((x1 + x2) / 2, 2.25, "micro-batch", ha="center", va="bottom", color=MUTED, fontsize=7.5)

    # Sub-caption
    ax.text(
        5.5,
        0.35,
        "Simulated Real-Time Streaming Pipeline for B.Tech MMD Evaluation",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=9,
        style="italic",
    )

    fig.tight_layout()
    return fig


def plot_streaming_metrics(latencies: List[float], total_records: List[int]) -> plt.Figure:
    """Plot micro-batch latency and cumulative records processed over time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.patch.set_facecolor(CARD)

    for ax in (ax1, ax2):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(color=GRID, alpha=0.5, linestyle="--")

    # Latency Plot
    ax1.set_title("Micro-Batch Latency (ms)", color=TEXT, fontsize=10, fontweight="bold", loc="left")
    ax1.set_xlabel("Batch Index", color=MUTED, fontsize=8.5)
    ax1.set_ylabel("Latency (ms)", color=MUTED, fontsize=8.5)
    batches = list(range(1, len(latencies) + 1))
    ax1.plot(batches, latencies, color=BLUE, marker="o", markersize=4, lw=1.6)
    if latencies:
        avg_lat = float(np.mean(latencies))
        ax1.axhline(avg_lat, color=WARN, linestyle="--", lw=1.1, label=f"Mean: {avg_lat:.1f}ms")
        ax1.legend(loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=7.5)

    # Cumulative Records Plot
    ax2.set_title("Cumulative Records Processed", color=TEXT, fontsize=10, fontweight="bold", loc="left")
    ax2.set_xlabel("Batch Index", color=MUTED, fontsize=8.5)
    ax2.set_ylabel("Records Count", color=MUTED, fontsize=8.5)
    ax2.bar(batches, total_records, color=GREEN, alpha=0.7, edgecolor=CARD)

    fig.tight_layout()
    return fig


# ==============================================================================
# BATCH VS STREAMING COMPARISON TABLE
# ==============================================================================
def get_batch_vs_streaming_comparison() -> pd.DataFrame:
    """Return structured comparison between Traditional Batch and Real-Time Streaming."""
    data = [
        {
            "Comparison Aspect": "1. Data Horizon",
            "Traditional Batch Processing": "Bounded, static snapshot (e.g. 27,075 CSV rows loaded all at once).",
            "Real-Time Stream Processing": "Unbounded, continuous data flow (records arriving continuously as games release).",
        },
        {
            "Comparison Aspect": "2. Ingestion Latency",
            "Traditional Batch Processing": "High latency (minutes or hours); scheduled daily or weekly rebuilds.",
            "Real-Time Stream Processing": "Low latency (sub-second or few seconds via micro-batches).",
        },
        {
            "Comparison Aspect": "3. Computation Model",
            "Traditional Batch Processing": "Static TF-IDF matrix generation (27,075 x 401) computed once at startup.",
            "Real-Time Stream Processing": "Incremental vector updates, streaming window aggregations, live query matching.",
        },
        {
            "Comparison Aspect": "4. Resource Utilization",
            "Traditional Batch Processing": "Periodic massive spikes in CPU/RAM during full matrix construction.",
            "Real-Time Stream Processing": "Predictable, steady resource consumption distributed over continuous micro-batches.",
        },
        {
            "Comparison Aspect": "5. Fault Tolerance",
            "Traditional Batch Processing": "Failures require restarting the entire batch job from zero.",
            "Real-Time Stream Processing": "Stateful checkpoints, offset replay (Kafka/Spark Structured Streaming watermarks).",
        },
        {
            "Comparison Aspect": "6. Recommender Role",
            "Traditional Batch Processing": "Historical catalogue exploration, baseline similarity indexing.",
            "Real-Time Stream Processing": "Instant recommendations for newly published games, dynamic price/rating reactions.",
        },
    ]
    return pd.DataFrame(data)
