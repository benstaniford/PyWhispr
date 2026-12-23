"""Decode-time vocabulary, against a toy transducer: one frame per token, no blanks."""

import numpy as np

from pywhispr.stt.boost import Booster, tokenize

TOKENS = [" the", " qu", "ad", " C", "la", "ud", "ude", " cl", "ause", ".", " ", "C", "l", "a", "u", "d", "e", "<blk>"]
IDS = {t: i for i, t in enumerate(TOKENS)}


class ToyAsr:
    _vocab = dict(enumerate(TOKENS))
    _blank_idx = IDS["<blk>"]
    _max_tokens_per_step = 10

    def _create_state(self):
        return ()

    def _decode(self, prev, state, frame):
        # Like the real one, the returned state knows `prev` and not what comes next.
        return frame, 1, (*state, *prev)


def frames(*scores):
    """One row per frame: {token: score}, everything else very unlikely."""
    enc = np.full((len(scores), len(TOKENS)), -30.0, dtype=np.float32)
    for row, wanted in zip(enc, scores, strict=True):
        for token, score in wanted.items():
            row[IDS[token]] = score
    return enc


def decode(enc, *terms):
    booster = Booster(ToyAsr(), terms)
    return "".join(TOKENS[i] for i in booster.decode(enc))



def test_tokenize_merges_in_vocabulary_order():
    ids = {t: i for i, t in enumerate(["ab", " a", "bc", " ", "a", "b", "c"])}
    assert tokenize(" abc", ids) == [ids[" "], ids["ab"], ids["c"]]
    assert tokenize(" xyz", ids) is None
    assert tokenize(" Claude", IDS) == [IDS[" C"], IDS["la"], IDS["ude"]]  # or the tests below prove nothing


def test_a_near_miss_becomes_the_term_and_only_when_listed():
    enc = frames({" the": 0}, {" qu": 0, " C": -2}, {"ad": 0, "la": -2}, {"ad": 0, "ude": -2}, {".": 0})
    assert decode(enc) == " the quadad."
    assert decode(enc, "Claude") == " the Claude."


def test_a_word_that_sounds_different_is_left_alone():
    enc = frames({" the": 0}, {" qu": 0, " C": -8}, {"ad": 0, "la": -8}, {"ad": 0, "ude": -8}, {".": 0})
    assert decode(enc, "Claude") == decode(enc)


def test_a_term_that_only_starts_right_is_left_alone():
    enc = frames({" the": 0}, {" cl": 0, " C": -1}, {"ause": 0, "la": -1}, {".": 0, "ude": -20})
    assert decode(enc, "Claude") == " the clause."


def test_a_term_covering_part_of_a_word_is_left_alone():
    enc = frames({" qu": 0, " C": -2}, {"ad": 0, "la": -2}, {"ad": 0, "ude": -2}, {"ad": 0}, {".": 0})
    assert decode(enc, "Claude") == decode(enc)


def test_a_long_term_does_not_win_on_length_alone():
    said = [{" qu": 0}, {"ad": 0}, {"ad": 0}, {"ad": 0}, {"ad": 0}, {"ad": 0}, {".": 0}]
    for row, token in zip(said, [" C", "la", "ude", "C", "la", "ude"], strict=False):
        row[token] = -2.5  # near enough per token, far too much in total
    enc = frames(*said)
    assert decode(enc, "ClaudeClaude") == decode(enc)
