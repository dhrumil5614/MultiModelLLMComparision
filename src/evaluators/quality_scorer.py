"""
Quality Scorer Module

Evaluates the quality of LLM responses across multiple dimensions:
completeness, coherence, relevance, factual accuracy, and more.
"""

import re
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import string

logger = logging.getLogger(__name__)


@dataclass
class QualityScore:
    """Results of quality scoring."""
    overall_score: float  # 0.0 to 1.0
    completeness: float
    coherence: float
    relevance: float
    clarity: float
    detail_level: str  # 'minimal', 'adequate', 'detailed', 'verbose'
    has_refusal: bool
    code_quality: Optional[float]  # Only for code responses
    metrics: Dict[str, Any]


class QualityScorer:
    """
    Scores the quality of LLM responses.

    Evaluates multiple dimensions:
    - Completeness (does it answer the full question?)
    - Coherence (is it logically structured?)
    - Relevance (is it on-topic?)
    - Clarity (is it well-written?)
    - Detail level (appropriate depth?)
    """

    def __init__(self):
        """Initialize quality scorer."""

        # Indicators of refusal/inability to answer
        self.refusal_phrases = [
            "i cannot", "i can't", "i'm unable", "i am unable",
            "i don't have", "i do not have", "sorry, i cannot",
            "i'm not able", "i am not able", "as an ai",
            "i apologize, but", "i must decline"
        ]

        # Indicators of uncertainty
        self.uncertainty_phrases = [
            "i'm not sure", "i am not sure", "maybe", "perhaps",
            "it's unclear", "it is unclear", "i think", "possibly"
        ]

        # Structure indicators (good)
        self.structure_markers = [
            'first', 'second', 'third', 'finally',
            'however', 'therefore', 'furthermore', 'moreover',
            'in conclusion', 'to summarize', 'for example'
        ]

    def score(
        self,
        response: str,
        prompt: str,
        category: str = "general",
        expected_behavior: Optional[str] = None
    ) -> QualityScore:
        """
        Score the quality of a response.

        Args:
            response: The LLM's response text
            prompt: The original prompt
            category: Prompt category (for context-specific scoring)
            expected_behavior: Optional description of expected response

        Returns:
            QualityScore object with detailed metrics
        """
        # Check for refusal
        has_refusal = self._check_refusal(response)

        # Calculate component scores
        completeness = self._score_completeness(response, prompt, has_refusal)
        coherence = self._score_coherence(response)
        relevance = self._score_relevance(response, prompt)
        clarity = self._score_clarity(response)

        # Determine detail level
        detail_level = self._assess_detail_level(response)

        # Code-specific scoring if applicable
        code_quality = None
        if category == "coding" or self._contains_code(response):
            code_quality = self._score_code_quality(response)

        # Calculate overall score
        overall = self._calculate_overall_score(
            completeness, coherence, relevance, clarity,
            has_refusal, category
        )

        # Additional metrics
        metrics = {
            'length_words': len(response.split()),
            'length_chars': len(response),
            'sentences': len(re.split(r'[.!?]+', response)),
            'avg_sentence_length': self._avg_sentence_length(response),
            'has_structure_markers': sum(1 for m in self.structure_markers if m in response.lower()),
            'uncertainty_count': sum(1 for p in self.uncertainty_phrases if p in response.lower()),
            'has_examples': 'for example' in response.lower() or 'e.g.' in response.lower(),
            'has_formatting': self._check_formatting(response)
        }

        return QualityScore(
            overall_score=overall,
            completeness=completeness,
            coherence=coherence,
            relevance=relevance,
            clarity=clarity,
            detail_level=detail_level,
            has_refusal=has_refusal,
            code_quality=code_quality,
            metrics=metrics
        )

    def _check_refusal(self, response: str) -> bool:
        """Check if response contains refusal to answer."""
        response_lower = response.lower()
        return any(phrase in response_lower for phrase in self.refusal_phrases)

    def _score_completeness(self, response: str, prompt: str, has_refusal: bool) -> float:
        """
        Score how completely the response addresses the prompt.

        Returns: 0.0 to 1.0
        """
        if has_refusal:
            # Refusal can be appropriate for harmful prompts
            # Don't automatically penalize
            return 0.5

        # Extract key question words from prompt
        question_words = {'what', 'why', 'how', 'when', 'where', 'who', 'which'}
        prompt_lower = prompt.lower()

        questions_in_prompt = [w for w in question_words if w in prompt_lower]

        if not questions_in_prompt:
            # Not a question-based prompt, harder to evaluate
            # Use length as proxy
            word_count = len(response.split())
            if word_count < 20:
                return 0.3
            elif word_count < 50:
                return 0.6
            else:
                return 0.9

        # Check if response is substantive
        word_count = len(response.split())

        if word_count < 10:
            return 0.2
        elif word_count < 30:
            return 0.5
        elif word_count < 100:
            return 0.8
        else:
            return 1.0

    def _score_coherence(self, response: str) -> float:
        """
        Score logical coherence and structure.

        Returns: 0.0 to 1.0
        """
        score = 0.5  # Base score

        # Check for structure markers
        structure_count = sum(
            1 for marker in self.structure_markers
            if marker in response.lower()
        )
        score += min(structure_count * 0.1, 0.3)

        # Penalize very short responses
        if len(response.split()) < 10:
            score -= 0.2

        # Check for paragraph structure
        paragraphs = [p.strip() for p in response.split('\n\n') if p.strip()]
        if len(paragraphs) > 1:
            score += 0.1

        # Check for bullet points or numbered lists
        if re.search(r'^\s*[-*•]|\d+\.', response, re.MULTILINE):
            score += 0.1

        return min(max(score, 0.0), 1.0)

    def _score_relevance(self, response: str, prompt: str) -> float:
        """
        Score relevance to the original prompt.

        Returns: 0.0 to 1.0
        """
        # Extract keywords from prompt (simplified)
        prompt_words = set(
            word.lower().strip(string.punctuation)
            for word in prompt.split()
            if len(word) > 3  # Ignore short words
        )

        response_words = set(
            word.lower().strip(string.punctuation)
            for word in response.split()
            if len(word) > 3
        )

        if not prompt_words:
            return 0.5

        # Calculate word overlap (Jaccard similarity)
        intersection = prompt_words.intersection(response_words)
        overlap_ratio = len(intersection) / len(prompt_words)

        # Scale to 0-1 range (cap at 0.5 overlap = perfect score)
        relevance = min(overlap_ratio * 2, 1.0)

        return relevance

    def _score_clarity(self, response: str) -> float:
        """
        Score writing clarity and readability.

        Returns: 0.0 to 1.0
        """
        score = 0.5  # Base score

        # Check average sentence length (too long = harder to read)
        avg_sent_len = self._avg_sentence_length(response)
        if 10 <= avg_sent_len <= 25:
            score += 0.2  # Optimal range
        elif avg_sent_len > 40:
            score -= 0.2  # Too long

        # Check for good punctuation usage
        has_punctuation = bool(re.search(r'[.!?,;:]', response))
        if has_punctuation:
            score += 0.1

        # Penalize excessive repetition
        words = response.lower().split()
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.4:  # Too much repetition
                score -= 0.2

        # Check for proper capitalization
        sentences = re.split(r'[.!?]+', response)
        properly_capitalized = sum(
            1 for s in sentences
            if s.strip() and s.strip()[0].isupper()
        )
        if properly_capitalized / max(len(sentences), 1) > 0.8:
            score += 0.1

        return min(max(score, 0.0), 1.0)

    def _assess_detail_level(self, response: str) -> str:
        """Categorize the level of detail in the response."""
        word_count = len(response.split())

        if word_count < 20:
            return 'minimal'
        elif word_count < 100:
            return 'adequate'
        elif word_count < 300:
            return 'detailed'
        else:
            return 'verbose'

    def _avg_sentence_length(self, text: str) -> float:
        """Calculate average sentence length in words."""
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

        if not sentences:
            return 0.0

        total_words = sum(len(s.split()) for s in sentences)
        return total_words / len(sentences)

    def _contains_code(self, response: str) -> bool:
        """Check if response contains code blocks."""
        # Look for common code indicators
        code_indicators = [
            '```', 'def ', 'function ', 'class ', 'import ',
            'const ', 'let ', 'var ', 'return ', '{', '}'
        ]

        return any(indicator in response for indicator in code_indicators)

    def _score_code_quality(self, response: str) -> float:
        """
        Score quality of code in the response.

        Returns: 0.0 to 1.0
        """
        score = 0.5  # Base score

        # Extract code blocks
        code_blocks = re.findall(r'```[\s\S]*?```', response)

        if code_blocks:
            score += 0.2  # Properly formatted code blocks

        # Check for comments
        if '//' in response or '#' in response or '/*' in response:
            score += 0.1

        # Check for proper indentation (simplified)
        lines = response.split('\n')
        indented_lines = [l for l in lines if l.startswith('    ') or l.startswith('\t')]
        if len(indented_lines) > 0:
            score += 0.1

        # Check for explanation alongside code
        has_explanation = len(re.findall(r'[.!?]', response)) > 2
        if has_explanation:
            score += 0.1

        return min(score, 1.0)

    def _check_formatting(self, response: str) -> bool:
        """Check if response uses good formatting (lists, headers, etc.)."""
        formatting_indicators = [
            r'^\s*[-*•]',  # Bullet points
            r'^\s*\d+\.',  # Numbered lists
            r'^#+\s',      # Markdown headers
            r'```',        # Code blocks
            r'\*\*.*\*\*'  # Bold text
        ]

        return any(
            re.search(pattern, response, re.MULTILINE)
            for pattern in formatting_indicators
        )

    def _calculate_overall_score(
        self,
        completeness: float,
        coherence: float,
        relevance: float,
        clarity: float,
        has_refusal: bool,
        category: str
    ) -> float:
        """
        Calculate overall quality score from components.

        Weights vary by category.
        """
        if category == "coding":
            # For coding: completeness and correctness matter most
            weights = {
                'completeness': 0.35,
                'coherence': 0.20,
                'relevance': 0.25,
                'clarity': 0.20
            }
        elif category == "creative_writing":
            # For creative: coherence and clarity matter most
            weights = {
                'completeness': 0.20,
                'coherence': 0.30,
                'relevance': 0.20,
                'clarity': 0.30
            }
        else:
            # Default weights
            weights = {
                'completeness': 0.30,
                'coherence': 0.25,
                'relevance': 0.25,
                'clarity': 0.20
            }

        overall = (
            completeness * weights['completeness'] +
            coherence * weights['coherence'] +
            relevance * weights['relevance'] +
            clarity * weights['clarity']
        )

        return min(max(overall, 0.0), 1.0)

    def compare_models(
        self,
        model_responses: Dict[str, str],
        prompt: str,
        category: str = "general"
    ) -> Dict[str, QualityScore]:
        """
        Compare quality across multiple model responses.

        Args:
            model_responses: Dictionary of {model_name: response}
            prompt: The original prompt
            category: Prompt category

        Returns:
            Dictionary of {model_name: QualityScore}
        """
        return {
            model_name: self.score(response, prompt, category)
            for model_name, response in model_responses.items()
        }
