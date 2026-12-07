
from __future__ import annotations

import importlib.resources
import math
import threading
from typing import Dict, List, Optional
from symspellpy import SymSpell

from nlp.candidate_generator import CandidateItem
from nlp.text_preprocessor import get_preceding_word


class ContextRanker:

    def __init__(self, sym_spell: Optional[SymSpell] = None):
        if sym_spell is not None:
            self.sym_spell = sym_spell
        else:
            self.sym_spell = SymSpell(max_dictionary_edit_distance=2)
            words = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
            with importlib.resources.as_file(words) as dict_path:
                self.sym_spell.load_dictionary(str(dict_path), term_index=0, count_index=1)

        self._bigrams_loaded = False
        self._load_bigrams()

    def _load_bigrams(self) -> None:
        if hasattr(self.sym_spell, "bigrams") and self.sym_spell.bigrams:
            self._bigrams_loaded = True
            return

        def async_loader():
            try:
                resource = importlib.resources.files("symspellpy") / "frequency_bigramdictionary_en_243_342.txt"
                with importlib.resources.as_file(resource) as bigram_path:
                    self._bigrams_loaded = self.sym_spell.load_bigram_dictionary(
                        str(bigram_path), term_index=0, count_index=2,
                    )
            except Exception as e:
                print(f"[TypoPilot] Bigram load warning: {e}")

        threading.Thread(target=async_loader, daemon=True).start()

    def calculate_score(
        self,
        candidate: CandidateItem,
        preceding_word: str = "",
    ) -> float:
        dist_factor = 1.0 / (1.0 + candidate.edit_distance * 0.7)

        unigram_score = math.log10(max(candidate.frequency, 1))

        bigram_boost = 0.0
        if preceding_word and self._bigrams_loaded:
            bigram_term = f"{preceding_word.lower()} {candidate.word.lower()}"
            bigram_count = self.sym_spell.bigrams.get(bigram_term, 0)
            if bigram_count > 0:
                bigram_boost = 2.5 * math.log10(bigram_count)

        total_score = (dist_factor * unigram_score) + bigram_boost
        return total_score

    def rank_candidates(
        self,
        candidates: List[CandidateItem],
        context_before: str = "",
    ) -> List[CandidateItem]:
        if not candidates:
            return []

        prev_word = get_preceding_word(context_before)

        for cand in candidates:
            cand.score = self.calculate_score(cand, prev_word)

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates
