from collections import defaultdict

from nlp2 import is_file_exist, read_files_into_lines, split_lines_by_punc, split_sentence_to_ngram_in_part, \
    split_sentence_to_array, join_words_to_sentence
from tqdm import tqdm


class Phraseg:

    def __init__(self, source, line_max_length=50, idf_chunk=500):
        if is_file_exist(source):
            content = read_files_into_lines(source)
        else:
            content = source.splitlines()
        self.idf_chunk = idf_chunk
        self.line_max_length = line_max_length
        self._phrases = None
        self.sentences = split_lines_by_punc(content, max_len=line_max_length)
        self.ngrams, self.idf = self._cal_ngrams_idf(self.sentences)

    def _cal_ngrams_idf(self, sentences, *, show_progress=True):
        ngrams = defaultdict(int)
        idf = defaultdict(int)
        _added = defaultdict(bool)
        chunks = self.idf_chunk
        if show_progress and sentences:
            sentences = tqdm(sentences, disable=None)
        for pos, sentence in enumerate(sentences):
            if chunks and pos % chunks == 0:
                _added = defaultdict(bool)
            part = split_sentence_to_ngram_in_part(sentence)
            for ngram in part:
                ngrams["." + ngram[0]] += 1
                for i in ngram:
                    ngrams[i] += 1
                    if not _added[i]:
                        idf[i] += 1
                        _added[i] = True
                ngrams[ngram[-1] + "."] += 1
        return ngrams, idf

    def _filter_condprob(self, sentence_array, ngrams, *, at_end=False):
        """Find repeated prefixes that can appear with different continuations.

        The first prefix is a single token. The other prefixes grow by one
        token at a time until the last one, whose continuation is a boundary.
        A query can contain an unseen continuation of a known phrase.
        """
        result = {}
        for i in range(1, len(sentence_array)):
            word = sentence_array[i]
            count = ngrams.get(word, 0)
            if not count:
                # All longer prefixes include the unseen word.
                break
            if i + 1 < len(sentence_array):
                following = ngrams.get(sentence_array[i + 1], 0)
            elif at_end:
                # A sentence boundary ends a candidate even if every occurrence
                # is final. A truncated n-gram window is not such a boundary.
                following = 0
            else:
                following = ngrams.get(word + ".", 0)
            if count > 1 and following < count:
                result[word] = following / count
        return result

    def _filter_second_frequently(self, result_dict):
        words = list(result_dict.keys())
        ngrams, _ = self._cal_ngrams_idf(words, show_progress=False)
        for word in words:
            keep = False
            for i in split_sentence_to_array(word):
                if ngrams[i] < self.ngrams[word]:
                    keep = True
            if not keep:
                result_dict.pop(word)
        return result_dict

    def _reverse_non_unique_mapping(self, d):
        dinv = defaultdict(list)
        for k, v in d.items():
            if str(v) in dinv:
                dinv[str(v)].append(k)
            else:
                dinv[str(v)] = [k]
        return dinv

    def _all_words_match_maximum_array(self, list_arr):
        return [word for word in list_arr
                if not any(word != other and word in other for other in list_arr)]

    def maximum_match_same_value(self, a):
        result = []
        res = self._reverse_non_unique_mapping(a)
        for key, value in res.items():
            if len(value) > 1:
                for i in self._all_words_match_maximum_array(value):
                    result.append(i)
            else:
                result.append(value[0])
        return result

    def _get_all_overlap(self, words_list, sentence):
        overlap_list = []
        for word in words_list:
            # if len(word) < 2:
            #     continue
            waitinglist = [word]
            word_index = sentence.find(word)
            if word_index >= 0:
                for length in range(1, len(word)):
                    left = sentence[word_index - length:word_index + len(word) - length]
                    right = sentence[word_index + length:word_index + len(word) + length]
                    if len(word) - len(left) < 2 and len(left) > 1:
                        waitinglist.append(left)
                    if len(word) - len(right) < 2 and len(right) > 1:
                        waitinglist.append(right)
            if waitinglist not in overlap_list:
                overlap_list.append(waitinglist)
        return overlap_list

    def _get_all_superlap(self, words_list, sentence):
        superlap_list = []
        for word in words_list:
            if len(word) < 2:
                continue
            waitinglist = [word]
            word_index = sentence.find(word)
            if word_index >= 0:
                for right_index in range(1, len(sentence) - word_index):
                    right = sentence[word_index:word_index + len(word) + right_index]
                    if len(right) > 1 and " " not in right:
                        waitinglist.append(right)
                for left_index in range(1, word_index):
                    left = sentence[word_index - left_index:word_index + len(word)]
                    if len(left) > 1 and " " not in left:
                        waitinglist.append(left)
                if waitinglist not in superlap_list:
                    superlap_list.append(waitinglist)
        return superlap_list

    def _get_superlap(self, words_list, sentence, ngrams):
        superlap_list = defaultdict(list)
        for word in words_list:
            if len(word) < 2:
                continue
            superlap_list[word] = {'left': [], "right": []}
            word_index = sentence.find(word)
            if word_index >= 0:
                for right_index in range(1, len(sentence) - word_index):
                    right = sentence[word_index:word_index + len(word) + right_index]
                    if len(right) > 1 and " " not in right and word not in superlap_list[word][
                        "right"] and right != word and right in ngrams and ngrams[right] > 0:
                        superlap_list[word]["right"].append(right)
                for left_index in range(1, word_index):
                    left = sentence[word_index - left_index:word_index + len(word)]
                    if len(left) > 1 and " " not in left and word not in superlap_list[word][
                        "left"] and left != word and left in ngrams and ngrams[left] > 0:
                        superlap_list[word]["left"].append(left)
        return superlap_list

    def _remove_by_overlap(self, array, sentence, ngrmas):
        result = []
        gaol = self._get_all_overlap(array, sentence)
        for i in gaol:
            max = 0
            word = ''
            if len(i) > 1:
                for j in i:
                    if ngrmas.get(j, 0) > max:
                        max = ngrmas[j]
                        word = j
            else:
                word = i[0]
            if len(word) > 0:
                result.append(word)
        return result

    def _remove_by_superlap(self, array, resarray, sentence):
        result = []
        big_list = self._get_all_superlap(array, sentence)
        for word_list in big_list:
            max = 0
            word = ''
            if len(word_list) > 1:
                for superword in word_list:
                    if resarray[superword] > max:
                        max = resarray[superword]
                        word = superword
            else:
                word = word_list[0]
            if len(word) > 0:
                result.append(word)
        return result

    def extract(self, sent=None, merge_overlap=True, result_word_minlen=1, line_max_length=None):
        """Return phrase scores using only counts from the original source.

        By default a query selects learned phrases, preserving their corpus
        scores. Use merge_overlap=False to experiment with raw candidates.
        The query length limit defaults to the one used to build this model.
        """
        if sent is None:
            sents = self.sentences
        else:
            limit = self.line_max_length if line_max_length is None else line_max_length
            sents = split_lines_by_punc(sent.splitlines(), max_len=limit)
            if not sents:
                return {}

        if not merge_overlap:
            scores = self._extract_candidates(sents, False, show_progress=sent is None)
        elif sent is None:
            scores = self._learned_phrases(show_progress=True)
        else:
            # A query boundary is not evidence of a phrase boundary in the
            # corpus. Match whole token sequences, never character substrings.
            scores = {}
            for sentence in sents:
                for part in split_sentence_to_ngram_in_part(sentence):
                    for word in part[1:]:
                        if self.ngrams.get(word, 0) < 2:
                            break
                        learned = self._learned_phrases(show_progress=False)
                        if word in learned:
                            scores[word] = learned[word]

        # Keep length limits and caller mutations out of the shared vocabulary.
        return {word: score for word, score in scores.items()
                if len(split_sentence_to_array(word)) > result_word_minlen}

    def _learned_phrases(self, *, show_progress):
        if self._phrases is None:
            self._phrases = self._extract_candidates(self.sentences, True, show_progress=show_progress)
        return self._phrases

    def _extract_candidates(self, sents, merge_overlap, *, show_progress):
        result_dict = defaultdict(int)
        if show_progress and sents:
            sents = tqdm(sents, disable=None)
        for sentence in sents:
            filter_dict = defaultdict(int)
            filter_arr = []
            ngram_part = split_sentence_to_ngram_in_part(sentence)
            if len(ngram_part) > 0:
                # Match overlaps against the same token spacing used as n-gram
                # keys, e.g. "AI 教室" even when the source contains "AI教室".
                sentence = join_words_to_sentence([part[0] for part in ngram_part])
                for start, part in enumerate(ngram_part):
                    filter_result = self._filter_condprob(
                        part, self.ngrams, at_end=start + len(part) == len(ngram_part)
                    )
                    for key, value in filter_result.items():
                        filter_dict[key] = self.ngrams[key]
                        filter_arr.append(key)
            if len(filter_dict) > 0:
                if merge_overlap:
                    filter_arr = self.maximum_match_same_value(filter_dict)
                    rm_sup = self._remove_by_superlap(filter_arr, filter_dict, sentence)
                    filter_arr = self._remove_by_overlap(rm_sup, sentence, self.ngrams)
                    gaol = self._all_words_match_maximum_array(filter_arr)
                    for i in gaol:
                        # Boundary markers have counts but no document frequency.
                        if self.idf.get(i):
                            result_dict[i] = self.ngrams[i] / self.idf[i]
                else:
                    for key in filter_arr:
                        result_dict[key] = self.ngrams[key] / self.idf[key]
        if merge_overlap and result_dict:
            result_dict = self._filter_second_frequently(result_dict)
        return result_dict
