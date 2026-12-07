
from __future__ import annotations

from typing import List, Optional

from config import TypoPilotConfig
from nlp.candidate_generator import CandidateGenerator
from nlp.context_ranker import ContextRanker


class SpellChecker:

    def __init__(self, config: TypoPilotConfig):
        self.config = config
        self.generator = CandidateGenerator(
            max_edit_distance=self.config.max_edit_distance,
            prefix_length=self.config.prefix_length,
        )
        self.ranker = ContextRanker(sym_spell=self.generator.sym_spell)

    def is_correct(self, word: str) -> bool:
        return self.generator.is_known_word(word)

    def get_suggestions(
        self,
        word: str,
        context_before: str = "",
        max_suggestions: Optional[int] = None,
    ) -> List[str]:
        limit = max_suggestions if max_suggestions is not None else self.config.max_suggestions
        if limit < 1:
            return []

        candidates = self.generator.generate(
            word=word,
            max_suggestions=limit * 2,
        )

        if not candidates:
            return []

        if context_before:
            candidates = self.ranker.rank_candidates(candidates, context_before=context_before)

        seen = set()
        unique_results: List[str] = []
        for c in candidates:
            if c.word not in seen:
                seen.add(c.word)
                unique_results.append(c.word.replace("'", "’") if "’" in word else c.word)
            if len(unique_results) >= limit:
                break

        return unique_results
