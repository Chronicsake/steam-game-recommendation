"""Tests for the HTML components in src/ui.py (real recommendations from the dataset)."""
import unittest

from src import ui
from tests.test_pipeline import get_system


class TestHelpers(unittest.TestCase):
    def test_short_number(self):
        self.assertEqual(ui.short_number(950), "950")
        self.assertEqual(ui.short_number(1500), "1.5K")
        self.assertEqual(ui.short_number(20000), "20K")
        self.assertEqual(ui.short_number(2_000_000), "2M")
        self.assertEqual(ui.short_number(0), "0")

    def test_similarity_color_bands(self):
        self.assertEqual(ui.similarity_color(0.95), ui.GREEN)
        self.assertEqual(ui.similarity_color(0.70), ui.ACCENT)
        self.assertEqual(ui.similarity_color(0.50), ui.AMBER)
        self.assertEqual(ui.similarity_color(0.10), ui.ORANGE)

    def test_rating_color_bands(self):
        self.assertEqual(ui.rating_color(90), ui.GREEN)
        self.assertEqual(ui.rating_color(70), ui.AMBER)
        self.assertEqual(ui.rating_color(30), ui.RED)
        self.assertEqual(ui.rating_color(None), ui.GREY)
        self.assertEqual(ui.rating_color(float("nan")), ui.GREY)

    def test_format_price(self):
        self.assertEqual(ui.format_price(0), "Free")
        self.assertIn("4.99", ui.format_price(4.99))

    def test_ring_percentage_is_clamped(self):
        self.assertIn("conic-gradient", ui.ring_html(0.873))
        self.assertIn("87.3%", ui.ring_html(0.873))
        self.assertIn("100.0%", ui.ring_html(1.7))
        self.assertIn("0.0%", ui.ring_html(-3))


class TestEscaping(unittest.TestCase):
    """Names come from a CSV, so they must never be able to inject HTML."""
    EVIL = '<script>alert(1)</script> & "quotes" <img src=x onerror=alert(2)>'

    def fake_record(self):
        return {"appid": 1, "name": self.EVIL, "rank": 1, "similarity": 0.5,
                "genres": [self.EVIL], "tags": [self.EVIL], "shared_features": [self.EVIL],
                "price": 1.0, "positive_pct": 50.0, "total_ratings": 10, "release_year": 2020,
                "developer": self.EVIL, "publisher": self.EVIL, "platforms": "windows",
                "owners_low": 0, "owners_high": 20000}

    def test_card_escapes_everything(self):
        markup = ui.game_card_html(self.fake_record())
        self.assertNotIn("<script>", markup)
        self.assertNotIn("<img src=x", markup)
        self.assertIn("&lt;script&gt;", markup)

    def test_picked_banner_escapes_everything(self):
        markup = ui.picked_html(self.fake_record())
        self.assertNotIn("<script>", markup)

    def test_table_and_tiles_escape(self):
        self.assertNotIn("<script>", ui.table_html(["h"], [[self.EVIL]]))
        self.assertNotIn("<script>", ui.tiles_html([(self.EVIL, self.EVIL)]))


class TestComponentsWithRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec, _ = get_system()
        cls.title = cls.rec.games.sort_values("total_ratings").iloc[-1]["display_name"]
        cls.results = cls.rec.recommend(cls.title, 5)

    def test_card_has_no_newlines_or_blank_lines(self):
        """Markdown treats blank lines / indentation as the end of an HTML block."""
        for rec in self.results.to_dict("records"):
            markup = ui.game_card_html(rec)
            self.assertNotIn("\n", markup)
            self.assertNotIn("  ", markup)

    def test_card_contents(self):
        rec = self.results.to_dict("records")[0]
        markup = ui.game_card_html(rec)
        self.assertIn(f"/app/{rec['appid']}", markup)       # Steam link
        self.assertIn("#1", markup)                          # rank badge
        self.assertIn(f"{rec['similarity'] * 100:.1f}%", markup)  # ring
        self.assertEqual(markup.count('class="pill shared"'), len(rec["shared_features"]))

    def test_cover_toggle(self):
        rec = self.results.to_dict("records")[0]
        self.assertIn("<img", ui.game_card_html(rec, show_cover=True))
        self.assertNotIn("<img", ui.game_card_html(rec, show_cover=False))

    def test_cover_placeholder_always_present(self):
        self.assertIn('class="initial"', ui.cover_html(1, "Zelda", show=False))

    def test_pills_have_no_duplicates(self):
        rec = self.results.to_dict("records")[0]
        rec["genres"] = ["Action", "Indie"]
        rec["tags"] = ["Action", "Co-op"]       # 'Action' is both a genre and a tag
        rec["shared_features"] = ["Action"]
        self.assertEqual(ui._pills_html(rec).count(">Action<"), 1)

    def test_hero_numbers(self):
        markup = ui.hero_html(27075, 29, 339, 401)
        for text in ("27,075", "339", "401"):
            self.assertIn(text, markup)

    def test_empty_state_and_steps_and_table(self):
        self.assertIn("recommendations will appear", ui.empty_state_html())
        self.assertEqual(ui.steps_html([("a", "b"), ("c", "d")]).count('class="step"'), 2)
        self.assertEqual(ui.table_html(["x"], [[1], [2], [3]]).count("<tr>"), 4)  # 1 header + 3 rows


if __name__ == "__main__":
    unittest.main()
