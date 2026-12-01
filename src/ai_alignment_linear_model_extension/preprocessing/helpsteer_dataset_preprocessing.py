from __future__ import annotations

import json
import math
import uuid

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class HelpSteerPreprocessor:
    """
    Preprocesses NVIDIA HelpSteer into one JSON file per prompt.

    Each prompt becomes an election.
    Each prompt-response pair becomes an alternative.
    Each rating criterion produces a separate weak ranking.
    Each alternative receives a sentence embedding.
    """

    CRITERIA = (
        "helpfulness",
        "correctness",
        "coherence",
        "complexity",
        "verbosity",
    )

    RATING_MIN = 0
    RATING_MAX = 4

    UUID_NAMESPACE = uuid.UUID(
        "a82e3e76-3f41-4c17-8f31-b2d8f51e4c10"
    )

    def __init__(
        self,
        dataset_name: str,
        output_path: str | Path,
        embedding_model_name: str = (
            "sentence-transformers/all-mpnet-base-v2"
        ),
        device: str | None = None,
        max_seq_length: int | None = None,
    ) -> None:

        self.dataset_name = dataset_name
        self.output_path = Path(output_path)

        self.embedding_model_name = embedding_model_name
        self.device = device
        self.max_seq_length = max_seq_length

        self._embedding_model = None
        self.embedding_dimension = None

    # ---------------------------------------------------------
    # Main processing method
    # ---------------------------------------------------------

    def process(self) -> dict[str, dict[str, int]]:

        print(f"Loading dataset: {self.dataset_name}")

        dataset = load_dataset(self.dataset_name)

        self.output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Load the embedding model only once.
        self._load_embedding_model()

        summaries = {}

        for split_name, split_dataset in dataset.items():

            summary = self._process_split(
                split_dataset=split_dataset,
                split_name=split_name,
            )

            summaries[split_name] = summary

        # Save preprocessing summary.
        summary_path = self.output_path / "summary.json"

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(
                summaries,
                file,
                indent=4,
            )

        print("\nPreprocessing completed.")
        print(f"Output directory: {self.output_path}")

        return summaries

    # ---------------------------------------------------------
    # Embedding model
    # ---------------------------------------------------------

    def _load_embedding_model(self) -> None:

        if self._embedding_model is None:

            print(
                f"Loading embedding model: "
                f"{self.embedding_model_name}"
            )

            self._embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
            )

            if self.max_seq_length is not None:
                self._embedding_model.max_seq_length = (
                    self.max_seq_length
                )

            self.embedding_dimension = (
                self._embedding_model
                .get_embedding_dimension()
            )

            print(
                f"Embedding dimension: "
                f"{self.embedding_dimension}"
            )

            print(
                f"Maximum sequence length: "
                f"{self._embedding_model.max_seq_length}"
            )

    def _generate_embedding(
        self,
        text: str,
    ) -> list[float]:

        # Encode exactly one candidate at a time.
        embedding = self._embedding_model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        return embedding.astype("float32").tolist()

    # ---------------------------------------------------------
    # Split processing
    # ---------------------------------------------------------

    def _process_split(
        self,
        split_dataset,
        split_name: str,
    ) -> dict[str, int]:

        required_columns = {
            "prompt",
            "response",
            *self.CRITERIA,
        }

        available_columns = set(
            split_dataset.column_names
        )

        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                f"Missing dataset columns: {missing_columns}"
            )

        # Group responses by their exact prompt.
        groups = defaultdict(list)

        skipped_rows = 0

        for row_index, row in enumerate(split_dataset):

            prompt = row["prompt"]
            response = row["response"]

            if (
                not isinstance(prompt, str)
                or not prompt.strip()
            ):
                skipped_rows += 1
                continue

            if (
                not isinstance(response, str)
                or not response.strip()
            ):
                skipped_rows += 1
                continue

            scores = self._extract_scores(row)

            if scores is None:
                skipped_rows += 1
                continue

            groups[prompt].append({
                "response": response,
                "scores": scores,
                "source_row_index": row_index,
            })

        # Create split-specific directory.
        split_path = self.output_path / split_name

        split_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_candidates = 0

        # Process one prompt at a time.
        for prompt, records in tqdm(
            groups.items(),
            desc=f"Processing prompts ({split_name})",
            total=len(groups),
        ):

            prompt_data = self._create_prompt_record(
                prompt=prompt,
                records=records,
                split_name=split_name,
            )

            prompt_id = prompt_data["prompt_id"]

            output_file = split_path / f"{prompt_id}.json"

            with output_file.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    prompt_data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            total_candidates += len(records)

        summary = {
            "num_prompts": len(groups),
            "num_candidates": total_candidates,
            "num_skipped_rows": skipped_rows,
            "num_json_files": len(groups),
            "embedding_dimension": self.embedding_dimension,
        }

        print(f"\nSplit: {split_name}")

        for key, value in summary.items():
            print(f"{key}: {value}")

        return summary

    # ---------------------------------------------------------
    # Score extraction and validation
    # ---------------------------------------------------------

    def _extract_scores(
        self,
        row: dict[str, Any],
    ) -> dict[str, int | float] | None:

        scores = {}

        for criterion in self.CRITERIA:

            value = row[criterion]

            if value is None:
                return None

            try:
                score = float(value)
            except (TypeError, ValueError):
                return None

            if (
                not math.isfinite(score)
                or not self.RATING_MIN <= score <= self.RATING_MAX
            ):
                return None

            scores[criterion] = (
                int(score)
                if score.is_integer()
                else score
            )

        return scores

    # ---------------------------------------------------------
    # UUID generation
    # ---------------------------------------------------------

    def _generate_prompt_id(
        self,
        prompt: str,
    ) -> str:

        identifier = (
            f"{self.dataset_name}/prompt/{prompt}"
        )

        return str(
            uuid.uuid5(
                self.UUID_NAMESPACE,
                identifier,
            )
        )

    def _generate_candidate_id(
        self,
        prompt: str,
        response: str,
        split_name: str,
        row_index: int,
    ) -> str:

        identifier = (
            f"{self.dataset_name}/"
            f"{split_name}/"
            f"{row_index}/"
            f"{prompt}/"
            f"{response}"
        )

        return str(
            uuid.uuid5(
                self.UUID_NAMESPACE,
                identifier,
            )
        )

    # ---------------------------------------------------------
    # Create one prompt JSON record
    # ---------------------------------------------------------

    def _create_prompt_record(
        self,
        prompt: str,
        records: list[dict],
        split_name: str,
    ) -> dict:

        prompt_id = self._generate_prompt_id(prompt)

        candidate_ids = []
        alternatives = {}
        alternative_metadata = {}
        alternative_feature_vectors = {}

        # Process each candidate individually.
        for record in records:

            response = record["response"]
            row_index = record["source_row_index"]

            candidate_id = self._generate_candidate_id(
                prompt=prompt,
                response=response,
                split_name=split_name,
                row_index=row_index,
            )

            candidate_ids.append(candidate_id)

            # Construct candidate text.
            candidate_text = (
                f"Question: {prompt}\n\n"
                f"Answer: {response}"
            )

            alternatives[candidate_id] = candidate_text

            # Store original response and ratings.
            alternative_metadata[candidate_id] = {
                "response": response,
                "scores": record["scores"],
                "source_row_index": row_index,
            }

            # Generate embedding for this candidate.
            alternative_feature_vectors[candidate_id] = (
                self._generate_embedding(candidate_text)
            )

        # Generate criterion-wise weak rankings.
        (
            rankings,
            preferences,
            ties,
            statistics,
        ) = self._build_criterion_rankings(
            candidate_ids,
            alternative_metadata,
        )

        return {
            "dataset": self.dataset_name,
            "split": split_name,

            "prompt_id": prompt_id,
            "title": prompt,
            "prompt": prompt,

            "num_alternatives": len(candidate_ids),
            "num_criteria": len(self.CRITERIA),

            "criteria": list(self.CRITERIA),

            "rating_scale": {
                "minimum": self.RATING_MIN,
                "maximum": self.RATING_MAX,
                "higher_is_better": True,
            },

            "candidate_ids": candidate_ids,

            "alternatives": alternatives,

            "alternative_metadata": alternative_metadata,

            "criterion_rankings": rankings,

            "pairwise_preferences": preferences,

            "pairwise_ties": ties,

            "criterion_statistics": statistics,

            "feature_model": self.embedding_model_name,

            "feature_dimension": self.embedding_dimension,

            "alternative_feature_vectors": (
                alternative_feature_vectors
            ),
        }

    # ---------------------------------------------------------
    # Criterion-wise weak rankings and pairwise preferences
    # ---------------------------------------------------------

    def _build_criterion_rankings(
        self,
        candidate_ids: list[str],
        alternative_metadata: dict,
    ):

        rankings = {}
        preferences = {}
        ties = {}
        statistics = {}

        for criterion in self.CRITERIA:

            score_groups = defaultdict(list)

            for candidate_id in candidate_ids:

                score = alternative_metadata[
                    candidate_id
                ]["scores"][criterion]

                score_groups[score].append(candidate_id)

            # Descending ranking; equal scores remain tied.
            criterion_ranking = [
                score_groups[score]
                for score in sorted(
                    score_groups.keys(),
                    reverse=True,
                )
            ]

            rankings[criterion] = criterion_ranking

            criterion_preferences = []
            criterion_ties = []

            for candidate_a, candidate_b in combinations(
                candidate_ids,
                2,
            ):

                score_a = alternative_metadata[
                    candidate_a
                ]["scores"][criterion]

                score_b = alternative_metadata[
                    candidate_b
                ]["scores"][criterion]

                if score_a > score_b:

                    preferred = candidate_a
                    less_preferred = candidate_b

                elif score_b > score_a:

                    preferred = candidate_b
                    less_preferred = candidate_a

                else:

                    criterion_ties.append({
                        "candidates": [
                            candidate_a,
                            candidate_b,
                        ],
                        "score": score_a,
                    })

                    continue

                criterion_preferences.append({
                    "preferred": preferred,
                    "less_preferred": less_preferred,
                    "score_difference": abs(
                        score_a - score_b
                    ),
                })

            preferences[criterion] = criterion_preferences
            ties[criterion] = criterion_ties

            statistics[criterion] = {
                "num_unique_scores": len(score_groups),
                "num_ranking_tiers": len(criterion_ranking),
                "num_strict_preferences": len(
                    criterion_preferences
                ),
                "num_ties": len(criterion_ties),
            }

        return (
            rankings,
            preferences,
            ties,
            statistics,
        )

