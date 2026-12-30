from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phraseg import Phraseg


TEXT = "巷口賣雲朵茶。今天雲朵茶特價。大家都喝雲朵茶。山海杯上市，山海杯有藍色。"


class SearchTest(unittest.TestCase):
    def test_cold_query_does_not_promote_a_fragment(self):
        model = Phraseg(TEXT)
        for partial in ("雲朵", "朵茶", "雲朵花", "另買朵茶"):
            with self.subTest(partial=partial):
                self.assertEqual(model.extract(partial + "。山海杯"), {"山海杯": 2.0})
        self.assertEqual(model.extract("雲朵", merge_overlap=False), {"雲朵": 3.0})

    def test_real_nested_term_can_still_be_found(self):
        model = Phraseg("雲朵茶。雲朵茶。雲朵茶室。雲朵茶室。")
        self.assertEqual(model.extract("雲朵茶"), {"雲朵茶": 4.0})
        self.assertEqual(model.extract("雲朵茶室"), model.extract())

    def test_newlines_break_phrases_in_both_modes(self):
        model = Phraseg(TEXT)
        for sep in ("\n", "\r", "\r\n", "\u2028"):
            for merge in (True, False):
                with self.subTest(sep=sep, merge=merge):
                    self.assertNotIn("雲朵茶", model.extract("雲朵" + sep + "茶", merge_overlap=merge))
            text = sep.join(("雲朵", "茶", "山海杯"))
            self.assertEqual(model.extract(text), {"山海杯": 2.0})

    def test_queries_honor_model_limit_or_explicit_override(self):
        query = "看" * 50 + "雲朵茶"
        high = Phraseg(TEXT, line_max_length=54)
        self.assertEqual(high.extract(query), {"雲朵茶": 3.0})
        self.assertEqual(high.extract(query, line_max_length=53), {})
        self.assertEqual(high.extract(query), {"雲朵茶": 3.0})
        self.assertEqual(Phraseg(TEXT).extract(query), {})
        self.assertIn("雲朵茶", Phraseg(TEXT).extract(query, line_max_length=54))
        short = Phraseg("雲朵茶。雲朵茶。", line_max_length=4)
        self.assertEqual(short.extract("買雲朵茶"), {})

    def test_english_matches_only_whole_tokens(self):
        model = Phraseg("I see blue clouds. We like blue clouds.")
        self.assertEqual(model.extract("blue\nclouds"), {})
        self.assertEqual(model.extract("notblue clouds"), {})
        self.assertEqual(model.extract("blue cloudsx"), {})
        self.assertEqual(model.extract("blue clouds"), {"blue clouds": 2.0})

    def test_query_cache_isolated_from_returned_dictionaries_and_options(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "語料.txt"
            path.write_text(TEXT, encoding="utf-8")
            model = Phraseg(path, idf_chunk=1)
        self.assertEqual(model.extract("山海杯", result_word_minlen=3), {})
        model.extract().clear()
        model.extract("山海杯").clear()
        self.assertEqual(model.extract(), {"雲朵茶": 1.0, "山海杯": 1.0})
        self.assertEqual(model.extract("山海杯"), {"山海杯": 1.0})

    def test_cold_query_stays_quiet_on_a_terminal(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True
        model = Phraseg(TEXT)
        before = dict(model.ngrams), dict(model.idf)
        with redirect_stderr(Terminal()) as err:
            self.assertEqual(model.extract("山海杯"), {"山海杯": 2.0})
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(before, (model.ngrams, model.idf))
