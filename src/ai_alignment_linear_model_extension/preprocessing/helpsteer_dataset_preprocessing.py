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
        self.prompt_truncation_side = "right"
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

            self._tokenizer = self._embedding_model.tokenizer

            # Check the underlying architecture's limits.
            # architecture_limit = self._embedding_mode

            if self.max_seq_length is not None:
                self._embedding_model.max_seq_length = self.max_seq_length

            self.embedding_dimension = self._embedding_model.get_embedding_dimension()

            print(f"Embedding dimension: "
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

    def _get_token_statistics(self, text: str) -> dict:

        encoded = self._tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        total_tokens = len(encoded["input_ids"])
        maximum_tokens = self._embedding_model.max_seq_length

        return {
            "input_tokens": total_tokens,
            "tokens_retained": min(total_tokens, maximum_tokens),
            "tokens_truncated": max(0, total_tokens - maximum_tokens),
            "was_truncated": total_tokens > maximum_tokens,
            "max_sequence_length": maximum_tokens,
        }

    # ---------------------------------------------------------
    # Split processing
    # ---------------------------------------------------------
    def _prepare_candidate_text(
        self,
        prompt: str,
        response: str,
    ) -> tuple[str, str, dict]:

        max_length = self.max_seq_length

        def compose_text(prompt_text: str) -> str: 
            return (
                f"Question: {prompt_text}\n\n"
                f"Answer: {response}"
            )

        def count_tokens(text: str) -> int:
            return len(
                self._tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )

        original_text = compose_text(prompt)

        original_token_count = count_tokens(original_text)

        prompt_token_ids = self._tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        original_prompt_tokens = len(prompt_token_ids)

        # No truncation necessary.
        if original_token_count <= max_length:

            return original_text, prompt, {
                "input_tokens_before": original_token_count,
                "input_tokens_after": original_token_count,
                "original_prompt_tokens": original_prompt_tokens,
                "retained_prompt_tokens": original_prompt_tokens,
                "truncated_prompt_tokens": 0,
                "was_prompt_truncated": False,
                "max_sequence_length": max_length,
            }

        # Check whether the complete response can fit even
        # when the prompt is removed entirely.
        minimum_text = compose_text("")

        if count_tokens(minimum_text) > max_length:
            raise ValueError(
                "Response itself exceeds the available token budget. "
                f"Maximum sequence length: {max_length}."
            )

        def decode_prompt(num_tokens: int) -> str:

            if num_tokens == 0:
                return ""

            if self.prompt_truncation_side == "right":
                selected_tokens = prompt_token_ids[:num_tokens]
            else:
                selected_tokens = prompt_token_ids[-num_tokens:]

            return self._tokenizer.decode(
                selected_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        # Find the maximum number of prompt tokens that fit,
        # while preserving the complete response.
        low = 0
        high = original_prompt_tokens
        best_prompt = ""

        while low <= high:

            mid = (low + high) // 2

            truncated_prompt = decode_prompt(mid)
            candidate_text = compose_text(truncated_prompt)

            token_count = count_tokens(candidate_text)

            if token_count <= max_length:
                best_prompt = truncated_prompt
                low = mid + 1
            else:
                high = mid - 1

        final_text = compose_text(best_prompt)
        final_token_count = count_tokens(final_text)

        retained_prompt_tokens = len(
            self._tokenizer.encode(
                best_prompt,
                add_special_tokens=False,
            )
        )

        return final_text, best_prompt, {
            "input_tokens_before": original_token_count,
            "input_tokens_after": final_token_count,
            "original_prompt_tokens": original_prompt_tokens,
            "retained_prompt_tokens": retained_prompt_tokens,
            "truncated_prompt_tokens": max(
                0,
                original_prompt_tokens - retained_prompt_tokens,
            ),
            "was_prompt_truncated": True,
            "max_sequence_length": max_length,
        }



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
        total_truncated_candidates = 0
        total_prompt_tokens_removed = 0

        maximum_original_input_tokens = 0
        maximum_final_input_tokens = 0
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
            token_stats = prompt_data["tokenization_statistics"]
            total_candidates += len(records)

            total_truncated_candidates += (
                token_stats["num_truncated_candidates"]
            )

            total_prompt_tokens_removed += (
                token_stats["total_prompt_tokens_removed"]
            )

            maximum_original_input_tokens = max(
                maximum_original_input_tokens,
                token_stats["maximum_original_input_tokens"],
            )

            maximum_final_input_tokens = max(
                maximum_final_input_tokens,
                token_stats["maximum_final_input_tokens"],
            )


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

        truncation_percentage = (
            100.0 * total_truncated_candidates / total_candidates
            if total_candidates else 0.0
        )

        
        summary = {
            "num_prompts": len(groups),
            "num_candidates": total_candidates,
            "num_skipped_rows": skipped_rows,
            "num_json_files": len(groups),
            "num_truncated_candidates": total_truncated_candidates,
            "truncation_percentage": truncation_percentage,
            "total_prompt_tokens_removed": total_prompt_tokens_removed,

            "maximum_original_input_tokens": maximum_original_input_tokens,
            "maximum_final_input_tokens": maximum_final_input_tokens,

            "max_sequence_length": self.max_seq_length,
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

            # Prepare the text, truncating only the prompt if necessary.
            candidate_text, embedding_prompt, token_stats = (
                self._prepare_candidate_text(
                    prompt=prompt,
                    response=response,
                )
            )

            alternatives[candidate_id] = candidate_text

            alternative_metadata[candidate_id] = {
                "response": response,
                "scores": record["scores"],
                "source_row_index": row_index,
                "original_prompt": prompt,
                "embedding_prompt": embedding_prompt,
                "token_statistics": token_stats,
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

        token_stats = [
            metadata["token_statistics"]
            for metadata in alternative_metadata.values()
        ]

        tokenization_summary = {
            "num_candidates": len(token_stats),

            "num_truncated_candidates": sum(
                item["was_prompt_truncated"]
                for item in token_stats
            ),

            "total_prompt_tokens_removed": sum(
                item["truncated_prompt_tokens"]
                for item in token_stats
            ),

            "maximum_original_input_tokens": max(
                (item["input_tokens_before"] for item in token_stats),
                default=0,
            ),

            "maximum_final_input_tokens": max(
                (item["input_tokens_after"] for item in token_stats),
                default=0,
            ),

            "max_sequence_length": self.max_seq_length,
        }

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
            "tokenization_statistics": tokenization_summary,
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






# class HelpSteerJsonFilePreprocessor:
#     """
#     Preprocesses an individual HelpSteer JSON file containing
#     alternatives and weak preference rankings.
#     """

#     def __init__(
#         self,
#         json_file_path: str | Path,
#         model: SentenceTransformer | None = None,
#     ) -> None:

#         self._json_file_path = Path(json_file_path)
#         self.model = model

#         with self._json_file_path.open(
#             "r",
#             encoding="utf-8",
#         ) as file:

#             self.instance = json.load(file)

#     def generate_json_dict(self) -> dict:

#         num_alternatives = self.instance["num_alternatives"]
#         num_voters = self.instance["num_voters"]

#         title = self.instance["title"]

#         alternative_description_dict = self.instance["alternatives"]

#         # Preserve weak preferences by converting lists
#         # representing tied alternatives into tuples.
#         preference_matrix = tuple(
#             tuple(
#                 tuple(tier)
#                 if isinstance(tier, (list, tuple))
#                 else tier
#                 for tier in ranking
#             )
#             for ranking in self.instance["preference_matrix"]
#         )

#         # Generate new embeddings if a model is supplied.
#         if self.model is not None:

#             alternative_feature_vectors = {}

#             for alt_uuid, description in (
#                 alternative_description_dict.items()
#             ):

#                 token_count = len(
#                     self.model.tokenizer(
#                         description,
#                         truncation=False,
#                         add_special_tokens=True,
#                     )["input_ids"]
#                 )

#                 if token_count > self.model.max_seq_length:
#                     raise ValueError(
#                         f"Alternative {alt_uuid} exceeds "
#                         "the model's maximum sequence length."
#                     )

#                 feature_vector = self.model.encode(
#                     description,
#                     normalize_embeddings=True,
#                 )

#                 alternative_feature_vectors[alt_uuid] = (
#                     feature_vector.tolist()
#                 )

#         # Otherwise, reuse the existing embeddings.
#         else:

#             alternative_feature_vectors = self.instance[
#                 "alternative_feature_vectors"
#             ]

#         return {
#             "num_alternatives": num_alternatives,
#             "num_voters": num_voters,
#             "title": title,
#             "alternatives": alternative_description_dict,
#             "criteria": self.instance["criteria"],
#             "criteria_scores": self.instance["criteria_scores"],
#             "preference_matrix": preference_matrix,
#             "number_of_unique_rankings": (
#                 self.instance["number_of_unique_rankings"]
#             ),
#             "alternative_feature_vectors": (
#                 alternative_feature_vectors
#             ),
#         }

