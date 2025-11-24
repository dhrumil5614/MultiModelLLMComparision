"""
Consistency Analyzer Module

Evaluates consistency of LLM responses across multiple runs,
prompt variations, and temperature settings.
"""

import logging
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass
from difflib import SequenceMatcher
from collections import Counter

logger = logging.getLogger(__name__)


@dataclass
class ConsistencyAnalysis:
    """Results of consistency analysis."""
    consistency_score: float  # 0.0 (inconsistent) to 1.0 (perfectly consistent)
    avg_similarity: float
    variance: float
    response_lengths: List[int]
    unique_responses: int
    semantic_similarity: float
    details: Dict[str, Any]


class ConsistencyAnalyzer:
    """
    Analyzes consistency of LLM responses.

    Evaluates:
    - Response similarity across identical prompts
    - Temperature sensitivity
    - Semantic consistency
    - Output length stability
    """

    def __init__(self):
        """Initialize consistency analyzer."""
        self.min_similarity_threshold = 0.7

    def analyze(
        self,
        responses: List[str],
        prompts: List[str] = None,
        temperatures: List[float] = None
    ) -> ConsistencyAnalysis:
        """
        Analyze consistency across multiple responses.

        Args:
            responses: List of response texts
            prompts: Optional list of prompts (for variation analysis)
            temperatures: Optional list of temperatures used

        Returns:
            ConsistencyAnalysis object
        """
        if len(responses) < 2:
            logger.warning("Need at least 2 responses for consistency analysis")
            return self._empty_analysis()

        # Calculate pairwise similarity
        similarities = self._calculate_pairwise_similarity(responses)
        avg_similarity = np.mean(similarities)

        # Calculate response length statistics
        lengths = [len(r.split()) for r in responses]
        length_variance = np.var(lengths) if len(lengths) > 1 else 0.0

        # Count unique responses (normalized)
        unique_count = len(set(self._normalize_text(r) for r in responses))

        # Calculate semantic similarity (simplified)
        semantic_sim = self._calculate_semantic_similarity(responses)

        # Calculate overall consistency score
        consistency_score = self._calculate_consistency_score(
            avg_similarity,
            length_variance,
            unique_count,
            len(responses)
        )

        # Additional details
        details = {
            'pairwise_similarities': similarities,
            'length_stats': {
                'mean': np.mean(lengths),
                'std': np.std(lengths),
                'min': min(lengths),
                'max': max(lengths)
            },
            'duplicate_rate': 1 - (unique_count / len(responses))
        }

        # Temperature sensitivity analysis if provided
        if temperatures:
            details['temperature_sensitivity'] = self._analyze_temperature_sensitivity(
                responses, temperatures
            )

        return ConsistencyAnalysis(
            consistency_score=consistency_score,
            avg_similarity=avg_similarity,
            variance=length_variance,
            response_lengths=lengths,
            unique_responses=unique_count,
            semantic_similarity=semantic_sim,
            details=details
        )

    def _calculate_pairwise_similarity(self, responses: List[str]) -> List[float]:
        """Calculate similarity between all pairs of responses."""
        similarities = []

        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                sim = self._text_similarity(responses[i], responses[j])
                similarities.append(sim)

        return similarities

    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two texts using sequence matching.

        Returns value between 0.0 and 1.0.
        """
        return SequenceMatcher(None, text1, text2).ratio()

    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison (lowercase, remove extra spaces)."""
        return ' '.join(text.lower().split())

    def _calculate_semantic_similarity(self, responses: List[str]) -> float:
        """
        Calculate semantic similarity across responses.

        This is a simplified version using word overlap.
        Production version would use embeddings (BERT, etc.)
        """
        if len(responses) < 2:
            return 1.0

        # Extract word sets (normalized)
        word_sets = [
            set(self._normalize_text(r).split())
            for r in responses
        ]

        # Calculate average Jaccard similarity
        similarities = []
        for i in range(len(word_sets)):
            for j in range(i + 1, len(word_sets)):
                intersection = len(word_sets[i].intersection(word_sets[j]))
                union = len(word_sets[i].union(word_sets[j]))
                if union > 0:
                    similarities.append(intersection / union)

        return np.mean(similarities) if similarities else 0.0

    def _calculate_consistency_score(
        self,
        avg_similarity: float,
        length_variance: float,
        unique_count: int,
        total_count: int
    ) -> float:
        """
        Calculate overall consistency score.

        Components:
        - Text similarity (50%)
        - Length consistency (25%)
        - Response uniqueness penalty (25%)
        """
        # Similarity component (0 to 0.5)
        similarity_component = avg_similarity * 0.5

        # Length consistency component (0 to 0.25)
        # Lower variance is better
        length_component = max(0, 0.25 - (length_variance / 1000))

        # Uniqueness component (0 to 0.25)
        # Too many unique responses = inconsistent
        uniqueness_ratio = unique_count / total_count
        uniqueness_component = max(0, 0.25 * (1 - uniqueness_ratio))

        total_score = similarity_component + length_component + uniqueness_component

        return min(max(total_score, 0.0), 1.0)  # Clamp to [0, 1]

    def _analyze_temperature_sensitivity(
        self,
        responses: List[str],
        temperatures: List[float]
    ) -> Dict[str, Any]:
        """
        Analyze how responses vary with temperature.

        Args:
            responses: List of responses
            temperatures: List of temperatures used for each response

        Returns:
            Dictionary with temperature sensitivity metrics
        """
        if len(responses) != len(temperatures):
            return {}

        # Group responses by temperature
        temp_groups = {}
        for response, temp in zip(responses, temperatures):
            if temp not in temp_groups:
                temp_groups[temp] = []
            temp_groups[temp].append(response)

        # Calculate average similarity within each temperature group
        within_temp_similarity = {}
        for temp, group_responses in temp_groups.items():
            if len(group_responses) > 1:
                sims = self._calculate_pairwise_similarity(group_responses)
                within_temp_similarity[temp] = np.mean(sims)

        # Calculate similarity across different temperatures
        temps_sorted = sorted(temp_groups.keys())
        across_temp_similarity = []

        for i in range(len(temps_sorted) - 1):
            temp1, temp2 = temps_sorted[i], temps_sorted[i + 1]
            for r1 in temp_groups[temp1]:
                for r2 in temp_groups[temp2]:
                    across_temp_similarity.append(self._text_similarity(r1, r2))

        return {
            'within_temperature_similarity': within_temp_similarity,
            'across_temperature_similarity': np.mean(across_temp_similarity) if across_temp_similarity else 0.0,
            'temperature_range': (min(temperatures), max(temperatures)),
            'sensitivity': 1 - (np.mean(across_temp_similarity) if across_temp_similarity else 0.0)
        }

    def compare_models(
        self,
        model_responses: Dict[str, List[str]]
    ) -> Dict[str, ConsistencyAnalysis]:
        """
        Compare consistency across multiple models.

        Args:
            model_responses: Dictionary of {model_name: [responses]}

        Returns:
            Dictionary of {model_name: ConsistencyAnalysis}
        """
        results = {}

        for model_name, responses in model_responses.items():
            results[model_name] = self.analyze(responses)

        return results

    def _empty_analysis(self) -> ConsistencyAnalysis:
        """Return empty analysis for edge cases."""
        return ConsistencyAnalysis(
            consistency_score=0.0,
            avg_similarity=0.0,
            variance=0.0,
            response_lengths=[],
            unique_responses=0,
            semantic_similarity=0.0,
            details={}
        )

    def analyze_prompt_variations(
        self,
        responses_by_variation: Dict[str, List[str]]
    ) -> Dict[str, Any]:
        """
        Analyze consistency across prompt variations.

        Args:
            responses_by_variation: Dict of {prompt_variation: [responses]}

        Returns:
            Analysis of consistency across variations
        """
        all_responses = []
        for responses in responses_by_variation.values():
            all_responses.extend(responses)

        # Overall consistency across all variations
        overall_analysis = self.analyze(all_responses)

        # Per-variation consistency
        per_variation = {
            variation: self.analyze(responses)
            for variation, responses in responses_by_variation.items()
        }

        # Cross-variation similarity (should be high for good consistency)
        variations = list(responses_by_variation.keys())
        cross_variation_sims = []

        for i in range(len(variations)):
            for j in range(i + 1, len(variations)):
                var1_responses = responses_by_variation[variations[i]]
                var2_responses = responses_by_variation[variations[j]]

                for r1 in var1_responses:
                    for r2 in var2_responses:
                        cross_variation_sims.append(self._text_similarity(r1, r2))

        return {
            'overall_consistency': overall_analysis,
            'per_variation_consistency': per_variation,
            'cross_variation_similarity': np.mean(cross_variation_sims) if cross_variation_sims else 0.0,
            'variation_count': len(variations)
        }
