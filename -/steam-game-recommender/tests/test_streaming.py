"""Unit tests for the Real-Time Streaming & Spark Modules."""
import unittest
import pandas as pd

from src.data_loader import load_raw_data
from src.preprocessing import clean_data
from src.recommender import build_recommender
from src.spark_streaming import check_spark_environment, get_spark_schema
from src.streaming import (
    StreamMicroBatchProcessor,
    create_streaming_architecture_diagram,
    get_batch_vs_streaming_comparison,
    plot_streaming_metrics,
)


class TestStreamingModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_data()
        cls.df, _ = clean_data(cls.raw)
        cls.recommender, _ = build_recommender()

    def test_check_spark_environment(self):
        env = check_spark_environment()
        self.assertIn("is_compatible", env)
        self.assertIn("has_pyspark", env)
        self.assertIn("has_java", env)
        self.assertIn("status_message", env)

    def test_stream_processor_reset(self):
        proc = StreamMicroBatchProcessor(self.df, self.recommender)
        self.assertEqual(proc.total_records_processed, 0)
        self.assertEqual(proc.total_batches_processed, 0)
        self.assertEqual(len(proc.price_history), 0)

    def test_stream_processor_batches(self):
        proc = StreamMicroBatchProcessor(self.df, self.recommender)
        batch = proc.get_sample_batch(batch_size=5, scenario="random")
        self.assertEqual(len(batch), 5)

        res = proc.process_micro_batch(batch, batch_id=1)
        self.assertEqual(res["batch_id"], 1)
        self.assertEqual(res["records_in_batch"], 5)
        self.assertEqual(res["total_processed"], 5)
        self.assertGreater(res["latency_ms"], 0.0)
        self.assertIn("running_avg_price", res)
        self.assertIn("top_genres", res)
        self.assertIn("recent_records", res)

    def test_stream_scenarios(self):
        proc = StreamMicroBatchProcessor(self.df, self.recommender)
        f2p_batch = proc.get_sample_batch(batch_size=4, scenario="f2p")
        self.assertEqual(len(f2p_batch), 4)
        self.assertTrue(all(f2p_batch["price"] == 0))

        recent_batch = proc.get_sample_batch(batch_size=4, scenario="recent")
        self.assertEqual(len(recent_batch), 4)
        self.assertTrue(all(recent_batch["release_year"] >= 2017))

    def test_architecture_diagram(self):
        fig = create_streaming_architecture_diagram()
        self.assertIsNotNone(fig)

    def test_streaming_metrics_plot(self):
        fig = plot_streaming_metrics([12.5, 9.8, 11.2], [5, 10, 15])
        self.assertIsNotNone(fig)

    def test_comparison_table(self):
        comp = get_batch_vs_streaming_comparison()
        self.assertGreaterEqual(len(comp), 5)
        self.assertIn("Traditional Batch Processing", comp.columns)
        self.assertIn("Real-Time Stream Processing", comp.columns)


if __name__ == "__main__":
    unittest.main()
