"""Unit tests for the Statistical Analysis Module."""
import unittest
import numpy as np
import pandas as pd

from src.data_loader import load_raw_data
from src.preprocessing import clean_data
from src.recommender import build_recommender
from src.statistical_analysis import (
    prepare_regression_data,
    run_ols_regression,
    plot_actual_vs_predicted,
    plot_residuals_distribution,
    plot_coefficients,
    run_recommender_hypothesis_test,
    run_f2p_vs_paid_hypothesis_test,
    run_price_vs_rating_hypothesis_test,
    get_plain_english_summary,
)


class TestStatisticalAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_data()
        cls.df, _ = clean_data(cls.raw)
        cls.recommender, _ = build_recommender()

    def test_prepare_regression_data(self):
        reg_df = prepare_regression_data(self.df)
        self.assertIn("log_reviews", reg_df.columns)
        self.assertIn("log_price", reg_df.columns)
        self.assertIn("centred_year", reg_df.columns)
        self.assertTrue(any(c.startswith("genre_") for c in reg_df.columns))
        self.assertEqual(len(reg_df), len(self.df))

    def test_run_ols_regression_default(self):
        res = run_ols_regression(self.df, target="log_reviews")
        self.assertIn("r2", res)
        self.assertIn("adj_r2", res)
        self.assertIn("mae", res)
        self.assertIn("rmse", res)
        self.assertIn("coef_table", res)
        self.assertIn("equation_latex", res)

        # R^2 should be positive and bounded between 0 and 1
        self.assertGreater(res["r2"], 0.25)
        self.assertLessEqual(res["r2"], 1.0)

        # MAE and RMSE must be finite positive numbers
        self.assertGreater(res["mae"], 0.0)
        self.assertGreater(res["rmse"], 0.0)

        # Check coefficient table
        coef_table = res["coef_table"]
        self.assertGreater(len(coef_table), 5)
        self.assertTrue("Variable" in coef_table.columns)

    def test_run_ols_regression_alternative_targets(self):
        res_price = run_ols_regression(self.df, target="log_price")
        self.assertGreater(res_price["r2"], 0.0)

        res_rating = run_ols_regression(self.df, target="positive_pct")
        self.assertGreater(res_rating["r2"], 0.0)

    def test_regression_plots(self):
        res = run_ols_regression(self.df, target="log_reviews")
        fig1 = plot_actual_vs_predicted(res, sample_size=100)
        self.assertIsNotNone(fig1)

        fig2 = plot_residuals_distribution(res)
        self.assertIsNotNone(fig2)

        fig3 = plot_coefficients(res)
        self.assertIsNotNone(fig3)

    def test_recommender_hypothesis_test(self):
        test_res = run_recommender_hypothesis_test(self.recommender, sample_size=50, seed=42)
        self.assertIn("test_statistic", test_res)
        self.assertIn("p_value", test_res)
        self.assertIn("reject_h0", test_res)
        self.assertGreater(test_res["model_rate"], test_res["random_rate"])
        self.assertTrue(test_res["reject_h0"])

    def test_f2p_vs_paid_hypothesis_test(self):
        test_res = run_f2p_vs_paid_hypothesis_test(self.df)
        self.assertIn("welch_t_stat", test_res)
        self.assertIn("t_pvalue", test_res)
        self.assertTrue(test_res["reject_h0"])
        self.assertGreater(test_res["mean_log_free"], test_res["mean_log_paid"])

    def test_price_vs_rating_hypothesis_test(self):
        test_res = run_price_vs_rating_hypothesis_test(self.df, min_reviews=50)
        self.assertIn("pearson_r", test_res)
        self.assertIn("spearman_rho", test_res)
        self.assertIn("reject_h0", test_res)

    def test_plain_english_summary(self):
        res = run_ols_regression(self.df, target="log_reviews")
        summary = get_plain_english_summary(res)
        self.assertIn("Model Explanatory Power", summary)
        self.assertIn("Prediction Accuracy", summary)


if __name__ == "__main__":
    unittest.main()
