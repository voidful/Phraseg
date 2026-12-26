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

    def test_english_and_empty_corpus(self):
        model = Phraseg("I see blue clouds today. Find blue clouds here. We like blue clouds.")
        self.assertIn("blue clouds", model.extract(sent="New blue clouds appear."))
        self.assertEqual(Phraseg("").extract("a new phrase"), {})

    def test_chunk_boundary_is_after_the_last_sentence_in_a_chunk(self):
        corpus = "好喝雲朵茶。雲朵茶特價。看看山海杯。"
        self.assertEqual(Phraseg(corpus, idf_chunk=2).idf["雲朵茶"], 1)
        self.assertEqual(Phraseg(corpus, idf_chunk=1).idf["雲朵茶"], 2)
        self.assertEqual(Phraseg(corpus, idf_chunk=0).idf["雲朵茶"], 1)
