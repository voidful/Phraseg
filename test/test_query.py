from contextlib import redirect_stderr
import io
import unittest

from phraseg import Phraseg


class QueryTest(unittest.TestCase):
    def setUp(self):
        self.model = Phraseg("巷口賣雲朵茶。今天雲朵茶特價。大家都喝雲朵茶。山海杯上市，山海杯有藍色。")

    def test_source_scores_are_unchanged_by_queries(self):
        expected = {"雲朵茶": 3.0, "山海杯": 2.0}
        self.assertEqual(self.model.extract(), expected)
        before = dict(self.model.ngrams), dict(self.model.idf)
        for query in ("早餐吃竹炭包，下午買竹炭包。", "今天天氣晴朗。", "", "龘", "!!"):
            for merge in (False, True):
                self.assertEqual(self.model.extract(query, merge_overlap=merge), {})
        self.assertEqual((self.model.ngrams, self.model.idf), before)
        self.assertEqual(self.model.extract(), expected)

    def test_unseen_neighbours(self):
        for query in ("雲朵茶", "這家雲朵茶剛賣完", "龘雲朵茶"):
            self.assertEqual(self.model.extract(query), {"雲朵茶": 3.0})
        self.assertEqual(self.model.extract("雲朵茶", result_word_minlen=3), {})

    def test_queries_are_quiet_even_on_a_terminal(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        with redirect_stderr(Terminal()) as err:
            self.assertEqual(self.model.extract(""), {})
            self.assertEqual(self.model.extract("松果糖"), {})
            self.assertEqual(self.model.extract("雲朵茶"), {"雲朵茶": 3.0})
        self.assertEqual(err.getvalue(), "")

    def test_noninteractive_corpus_does_not_write_progress(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(Phraseg("竹露茶。竹露茶。竹露茶。").extract(), {"竹露茶": 3.0})
        self.assertEqual(err.getvalue(), "")

    def test_english_and_empty_corpus(self):
        model = Phraseg("I see blue clouds today. Find blue clouds here. We like blue clouds.")
        self.assertIn("blue clouds", model.extract(sent="New blue clouds appear."))
        self.assertEqual(Phraseg("").extract("a new phrase"), {})

    def test_chunk_boundary_is_after_the_last_sentence_in_a_chunk(self):
        corpus = "好喝雲朵茶。雲朵茶特價。看看山海杯。"
        self.assertEqual(Phraseg(corpus, idf_chunk=2).idf["雲朵茶"], 1)
        self.assertEqual(Phraseg(corpus, idf_chunk=1).idf["雲朵茶"], 2)
        self.assertEqual(Phraseg(corpus, idf_chunk=0).idf["雲朵茶"], 1)

    def test_phrase_at_repeated_sentence_boundaries(self):
        model = Phraseg("漁村賣冬瓜水。大家愛冬瓜水。巷口也賣冬瓜水。")
        for sentence in (None, "冬瓜水", "冬瓜水剛到。"):
            with self.subTest(sentence=sentence):
                self.assertEqual(model.extract(sent=sentence), {"冬瓜水": 3.0})

    def test_mixed_script_matches_normalized_ngram_spacing(self):
        model = Phraseg("龘博士用AI教室，歡迎加入AI教室！龘博士來上課。我要去AI教室。")
        self.assertEqual(model.extract(), {"AI 教室": 3.0, "龘博士": 2.0})
        for sentence in ("去AI教室了。", "去 AI 教室了。"):
            self.assertEqual(model.extract(sent=sentence), {"AI 教室": 3.0})

    def test_truncated_window_is_not_a_sentence_end(self):
        sequence = "甲乙丙丁戊己庚辛壬癸甲乙丙丁戊己庚辛"
        model = Phraseg(sequence + "。" + sequence + "。")
        self.assertNotIn(sequence[:14], model.extract(merge_overlap=False))
