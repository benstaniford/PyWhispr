"""Listen for the user's vocabulary while decoding, not only after it.

At every word the greedy decoder is about to write, each vocabulary term whose first
token is at all plausible is *forced* through the model over the same audio, and
replaces the greedy words only if the model scores it nearly as well. Whole terms are
compared with whole words, so a term that merely starts right changes nothing, and
with no terms the output is exactly onnx-asr's.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

# How much worse (in log-probability, per term token) a term may score and still win.
# Measured: right answers came in above -2.6, wrong ones below -4.2. Raise it to
# hear terms more eagerly.
BONUS_PER_TOKEN = 3.0
# The most a whole term may be behind. Without it a long term is let off so much that
# it beats anything: "Okay." became "Kubernetes.".
MAX_BONUS = 12.0
# A term is not tried where its first token is this much less likely than the best one.
FIRST_TOKEN_GAP = 9.0
# Longest a term may take to say, in encoder frames of 80 ms.
MAX_FRAMES = 40


def tokenize(text: str, ids: dict[str, int]) -> list[int] | None:
    """BPE-encode ``text`` the way the model writes it; None if it has no such letters.

    A SentencePiece BPE vocabulary is numbered in merge order, so merging the
    lowest-numbered pair first is the real encoding without the tokenizer itself.
    """
    pieces = list(text)
    while True:
        pairs = [
            (ids[a + b], i)
            for i, (a, b) in enumerate(zip(pieces, pieces[1:], strict=False))
            if a + b in ids
        ]
        if not pairs:
            break
        _, i = min(pairs)
        pieces[i : i + 2] = [pieces[i] + pieces[i + 1]]
    return [ids[p] for p in pieces] if all(p in ids for p in pieces) else None


class Booster:
    """Greedy TDT decoding of one utterance at a time, biased towards ``phrases``.

    ``asr`` is onnx-asr's transducer model; this is its decoding loop with a second
    opinion at each word.
    """

    def __init__(self, asr, phrases: Iterable[str]):
        self._asr = asr
        self._blank = asr._blank_idx
        self._text = asr._vocab
        ids = {t: i for i, t in asr._vocab.items()}
        phrases = list(phrases)
        self._terms = [t for p in phrases if (t := tokenize(" " + p, ids))]
        # "dot Claude" is often written "my.cloud", where the word has no space.
        self._glued = [t for p in phrases if (t := tokenize(p, ids))]
        self._cache: dict = {}

    def _step(self, enc, t: int, state, last: int | None):
        """One model call, remembered: the greedy path and every term share most of them."""
        # `last` too: the state returned has only consumed `last`, not what is written next.
        key = (t, id(state), last)
        if key not in self._cache:
            logits, step, new_state = self._asr._decode([] if last is None else [last], state, enc[t])
            logp = logits - logits.max()
            logp = logp - np.log(np.exp(logp).sum())
            # `state` is kept too, so its id cannot be reused while the cache lives.
            self._cache[key] = (logp, int(logp.argmax()), step, new_state, state)
        return self._cache[key][:4]

    def _walk(self, enc, t: int, state, last: int | None, forced: Iterable[int] = ()) -> Iterator:
        """Decode greedily from ``t``, writing the ``forced`` tokens first.

        Yields (t, token or None for blank, score, next t, state before, state after).
        """
        forced = list(forced)
        emitted = 0
        while t < len(enc):
            logp, token, step, new_state = self._step(enc, t, state, last)
            if forced and token != self._blank:
                token = forced.pop(0)
            at, before = t, state
            if token != self._blank:
                state, last = new_state, token
                emitted += 1
            if step > 0:
                t, emitted = t + step, 0
            elif token == self._blank or emitted == self._asr._max_tokens_per_step:
                t, emitted = t + 1, 0
            yield at, None if token == self._blank else token, float(logp[token]), t, before, state

    def decode(self, enc: np.ndarray) -> list[int]:
        self._cache = {}
        tokens: list[int] = []
        t, state = 0, self._asr._create_state()
        while t < len(enc):
            for at, token, _, _, before, _ in self._walk(enc, t, state, tokens[-1] if tokens else None):
                if token is None:
                    continue
                if hit := self._better_term(enc, at, before, tokens[-1] if tokens else None, token):
                    term, t, state = hit
                    tokens += term
                    break
                tokens.append(token)
            else:
                break
        self._cache = {}
        return tokens

    def _better_term(self, enc, t: int, state, last: int | None, token: int):
        """(term, end, state) of the vocabulary term to write at ``t`` instead of ``token``."""
        if self._text[token].startswith(" "):
            terms = self._terms
        elif self._starts_glued(token, last):
            terms = self._glued
        else:
            return None  # part way through a word
        logp = self._step(enc, t, state, last)[0]
        terms = [term for term in terms if logp[term[0]] >= logp[token] - FIRST_TOKEN_GAP]
        if not terms:
            return None

        greedy = []  # (t, token, score) of what would be written otherwise
        for at, said, score, *_ in self._walk(enc, t, state, last):
            if at - t > MAX_FRAMES:
                break
            greedy.append((at, said, score))
        worst = sum(score for _, _, score in greedy)

        best, best_margin = None, 0.0
        for term in terms:
            bonus = min(BONUS_PER_TOKEN * len(term), MAX_BONUS)
            fit = self._force(enc, t, state, last, term, worst - bonus + best_margin)
            if fit is None:
                continue
            score, end, after = fit
            margin = bonus + score - sum(s for at, _, s in greedy if at < end)
            said = [tok for at, tok, _ in greedy if at < end and tok is not None]
            if margin > best_margin and said[: len(term)] != term and self._ends_word(enc, end, after, term[-1]):
                best, best_margin = (term, end, after), margin
        return best

    def _force(self, enc, t: int, state, last: int | None, term: list[int], floor: float):
        """(score, end, state) of saying ``term`` at ``t``; None once it falls below ``floor``."""
        score, left = 0.0, len(term)
        for at, token, s, end, _, after in self._walk(enc, t, state, last, term):
            score += s
            if score <= floor or at - t > MAX_FRAMES:
                return None
            left -= token is not None
            if left == 0:
                return score, end, after
        return None

    def _ends_word(self, enc, t: int, state, last: int) -> bool:
        """Is what follows a new word? If not, the term covers only part of one."""
        for at, token, *_ in self._walk(enc, t, state, last):
            if token is not None:
                return not self._text[token][:1].isalnum()
            if at - t > MAX_FRAMES:
                break
        return True

    def _starts_glued(self, token: int, last: int | None) -> bool:
        return self._text[token][:1].isalnum() and last is not None and not self._text[last][-1:].isalnum()
