# # src/ai_alignment_linear_model_extension/models/voter.py

# from dataclasses import dataclass, field
# from typing import TypeAlias


# AlternativeId: TypeAlias = int | str
# RankingTier: TypeAlias = tuple[AlternativeId, ...]
# Ranking: TypeAlias = tuple[RankingTier, ...]


# @dataclass(frozen=True, slots=True)
# class Voter:
#     """
#     Represents a voter with a complete weak ranking of alternatives.

#     A ranking consists of ordered tiers, with:
#         - Earlier tiers preferred over later tiers.
#         - Alternatives within the same tier considered tied.

#     Strict rankings are also supported.
#     """

#     id: int | str
#     ranking: tuple[AlternativeId, ...] | Ranking

#     _rank_lookup: dict[AlternativeId, int] = field(
#         init=False,
#         repr=False,
#         compare=False,
#     )

#     def __post_init__(self) -> None:

#         if not self.ranking:
#             raise ValueError("Ranking cannot be empty.")

#         # Support both strict and weak rankings.
#         first_element = self.ranking[0]

#         if isinstance(first_element, (tuple, list)):
#             # Weak ranking: tuple of ranking tiers.
#             tiers = tuple(
#                 tuple(tier) for tier in self.ranking
#             )

#             if any(not tier for tier in tiers):
#                 raise ValueError("Ranking cannot contain empty tiers.")

#             if any(
#                 not isinstance(alternative, (int, str))
#                 for tier in tiers
#                 for alternative in tier
#             ):
#                 raise ValueError("Invalid alternative ID.")

#         else:
#             # Strict ranking: convert each alternative into a singleton tier.
#             if any(
#                 not isinstance(alternative, (int, str))
#                 for alternative in self.ranking
#             ):
#                 raise ValueError("Invalid alternative ID.")

#             tiers = tuple(
#                 (alternative,)
#                 for alternative in self.ranking
#             )

#         # Flatten the tiers for validation.
#         alternatives = [
#             alternative
#             for tier in tiers
#             for alternative in tier
#         ]

#         if len(set(alternatives)) != len(alternatives):
#             raise ValueError(
#                 "Ranking contains duplicate alternatives."
#             )

#         # Normalize the ranking representation.
#         object.__setattr__(self, "ranking", tiers)

#         # Map every alternative to its tier position.
#         object.__setattr__(
#             self,
#             "_rank_lookup",
#             {
#                 alternative: position
#                 for position, tier in enumerate(tiers)
#                 for alternative in tier
#             },
#         )

#     @property
#     def num_alternatives(self) -> int:
#         return sum(len(tier) for tier in self.ranking)

#     @property
#     def num_tiers(self) -> int:
#         return len(self.ranking)

#     def prefers(
#         self,
#         a: AlternativeId,
#         b: AlternativeId,
#     ) -> bool:
#         """
#         Return True iff a is strictly preferred to b.

#         Returns False when a and b are tied.
#         """
#         return self._rank_lookup[a] < self._rank_lookup[b]

#     def tied(
#         self,
#         a: AlternativeId,
#         b: AlternativeId,
#     ) -> bool:
#         """Return True iff a and b belong to the same tier."""
#         return self._rank_lookup[a] == self._rank_lookup[b]

#     def rank_of(self, alternative: AlternativeId) -> int:
#         """
#         Return the tier position of an alternative (0 = best).

#         Tied alternatives receive the same rank.
#         """
#         return self._rank_lookup[alternative]

#     def compare(
#         self,
#         a: AlternativeId,
#         b: AlternativeId,
#     ) -> int:
#         """
#         Compare two alternatives.

#         Returns:
#             -1: a is preferred to b.
#              0: a and b are tied.
#              1: b is preferred to a.
#         """
#         rank_a = self._rank_lookup[a]
#         rank_b = self._rank_lookup[b]

#         if rank_a < rank_b:
#             return -1

#         if rank_a > rank_b:
#             return 1

#         return 0

#     def __str__(self) -> str:
#         return (
#             f"Voter(id={self.id}, ranking={self.ranking})"
#         )


# src/ai_alignment_linear_model_extension/models/voter.py

# from dataclasses import dataclass, field
# from typing import Dict


# @dataclass(frozen=True, slots=True)
# class Voter:
#     """Represents a voter with a complete ranking of alternatives."""

#     id: int | str
#     ranking: tuple[int | str, ...]
#     _rank_lookup: Dict[int | str, int] = field(
#         init=False,
#         repr=False,
#         compare=False,
#     )

#     def __post_init__(self) -> None:
#         if len(self.ranking) == 0:
#             raise ValueError("Ranking cannot be empty.")

#         if len(set(self.ranking)) != len(self.ranking):
#             raise ValueError("Ranking contains duplicate alternatives.")

#         object.__setattr__(
#             self,
#             "_rank_lookup",
#             {
#                 alternative: position
#                 for position, alternative in enumerate(self.ranking)
#             },
#         )

#     @property
#     def num_alternatives(self) -> int:
#         return len(self.ranking)

#     def prefers(self, a: int, b: int) -> bool:
#         """Return True iff this voter prefers a over b."""
#         return self._rank_lookup[a] < self._rank_lookup[b]

#     def is_indifferent(self, a: int, b: int) -> bool:
#         """Return True iff this voter is indifferent between a and b."""
#         return self._rank_lookup[a] == self._rank_lookup[b]

#     def rank_of(self, alternative: int) -> int:
#         """Return the position of an alternative in the ranking (0 = best)."""
#         return self._rank_lookup[alternative]

#     def __str__(self) -> str:
#         return (
#             f"Voter(id={self.id}, ranking={self.ranking})"
#         )
        
        
from dataclasses import dataclass, field
from typing import Sequence


AlternativeID = int | str
RankingEntry = AlternativeID | Sequence[AlternativeID]


@dataclass(frozen=True, slots=True)
class Voter:
    """Represents a voter with a complete strict or weak ranking."""

    id: int | str
    ranking: Sequence[RankingEntry]

    _rank_lookup: dict[AlternativeID, int] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:

        if len(self.ranking) == 0:
            raise ValueError("Ranking cannot be empty.")

        rank_lookup: dict[AlternativeID, int] = {}
        normalized_ranking = []

        for position, entry in enumerate(self.ranking):

            # Weak preference: alternatives tied at the same rank.
            if isinstance(entry, (tuple, list)):

                if len(entry) == 0:
                    raise ValueError("Preference tier cannot be empty.")

                alternatives = tuple(entry)
                normalized_ranking.append(alternatives)

            # Strict preference: individual alternative.
            else:
                alternatives = (entry,)
                normalized_ranking.append(entry)

            for alternative in alternatives:

                if not isinstance(alternative, (int, str)):
                    raise ValueError("Invalid alternative ID.")

                if alternative in rank_lookup:
                    raise ValueError(
                        "Ranking contains duplicate alternatives."
                    )

                rank_lookup[alternative] = position

        object.__setattr__(
            self,
            "ranking",
            tuple(normalized_ranking),
        )

        object.__setattr__(
            self,
            "_rank_lookup",
            rank_lookup,
        )

    @property
    def num_alternatives(self) -> int:
        return len(self._rank_lookup)
    
    @property
    def alternative_ids(self) -> frozenset[AlternativeID]:
        return frozenset(self._rank_lookup)

    def prefers(
        self,
        a: AlternativeID,
        b: AlternativeID,
    ) -> bool:
        """Return True iff this voter strictly prefers a over b."""
        return self._rank_lookup[a] < self._rank_lookup[b]

    def rank_of(
        self,
        alternative: AlternativeID,
    ) -> int:
        """Return the rank of an alternative (0 = best)."""
        return self._rank_lookup[alternative]

    def is_indifferent(
        self,
        a: AlternativeID,
        b: AlternativeID,
    ) -> bool:
        """Return True iff the voter is indifferent between a and b."""
        return self._rank_lookup[a] == self._rank_lookup[b]

    def __str__(self) -> str:
        return f"Voter(id={self.id}, ranking={self.ranking})"
