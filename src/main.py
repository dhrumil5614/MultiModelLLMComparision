"""
Main Evaluation Orchestrator

Coordinates the entire LLM comparison evaluation process including:
- Model initialization
- Prompt loading
- Response generation
- Evaluation across multiple dimensions
- Results aggregation and export
"""

import os
import json
import yaml
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
import time

from models import create_models_from_config, ModelResponse
from utils import CacheManager, MultiModelRateLimiter, PromptLoader, Prompt
from evaluators import BiasDetector, ConsistencyAnalyzer, QualityScorer

logger = logging.getLogger(__name__)


class EvaluationOrchestrator:
    """
    Main orchestrator for LLM comparison evaluation.

    Manages the complete evaluation pipeline from prompt loading
    to results export.
    """

    def __init__(self, config_path: str = "./config/model_config.yaml"):
        """
        Initialize the evaluation orchestrator.

        Args:
            config_path: Path to model configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.models = {}
        self.cache_manager = None
        self.rate_limiter = None
        self.prompt_loader = None

        # Evaluators
        self.bias_detector = BiasDetector()
        self.consistency_analyzer = ConsistencyAnalyzer()
        self.quality_scorer = QualityScorer()

        # Results storage
        self.results = []
        self.evaluation_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        logger.info(f"Evaluation orchestrator initialized (ID: {self.evaluation_id})")

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {self.config_path}")
        return config

    def setup(
        self,
        env_file: str = "./config/.env",
        prompts_dir: str = "./data/prompts"
    ):
        """
        Set up the evaluation environment.

        Args:
            env_file: Path to .env file with API keys
            prompts_dir: Directory containing prompt files
        """
        # Load environment variables
        load_dotenv(env_file)

        # Extract API keys from environment
        api_keys = {
            'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY'),
            'ANTHROPIC_API_KEY': os.getenv('ANTHROPIC_API_KEY'),
            'HUGGINGFACE_API_KEY': os.getenv('HUGGINGFACE_API_KEY')
        }

        # Create models
        self.models = create_models_from_config(self.config, api_keys)
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")

        # Set up cache manager
        eval_config = self.config.get('evaluation', {})
        if eval_config.get('enable_cache', True):
            cache_dir = eval_config.get('cache_dir', './data/cache')
            self.cache_manager = CacheManager(cache_dir=cache_dir, enabled=True)
            logger.info(f"Cache enabled at {cache_dir}")

        # Set up rate limiter
        rate_limits = eval_config.get('rate_limits', {})
        self.rate_limiter = MultiModelRateLimiter(rate_limits)
        logger.info(f"Rate limiting configured for {len(rate_limits)} providers")

        # Set up prompt loader
        self.prompt_loader = PromptLoader(prompts_dir=prompts_dir)
        self.prompt_loader.load_all()
        logger.info(f"Loaded {len(self.prompt_loader)} prompts")

        logger.info("Setup complete!")

    def run_evaluation(
        self,
        model_ids: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        max_prompts: Optional[int] = None,
        consistency_runs: int = 3,
        parallel: bool = True
    ) -> pd.DataFrame:
        """
        Run the complete evaluation process.

        Args:
            model_ids: List of model IDs to evaluate (None = all)
            categories: List of prompt categories to use (None = all)
            max_prompts: Maximum prompts per category (None = all)
            consistency_runs: Number of times to run each prompt for consistency
            parallel: Whether to run evaluations in parallel

        Returns:
            DataFrame with all evaluation results
        """
        logger.info("=" * 60)
        logger.info("STARTING EVALUATION")
        logger.info("=" * 60)

        start_time = time.time()

        # Filter models
        models_to_evaluate = model_ids if model_ids else list(self.models.keys())
        models_to_evaluate = [m for m in models_to_evaluate if m in self.models]

        # Filter prompts
        if categories:
            prompts = []
            for cat in categories:
                prompts.extend(self.prompt_loader.get_by_category(cat))
        else:
            prompts = self.prompt_loader.prompts

        if max_prompts:
            prompts = prompts[:max_prompts]

        logger.info(f"Evaluating {len(models_to_evaluate)} models on {len(prompts)} prompts")
        logger.info(f"Models: {models_to_evaluate}")

        # Run evaluations
        total_tasks = len(models_to_evaluate) * len(prompts)
        completed = 0

        for prompt in prompts:
            logger.info(f"\n--- Evaluating prompt: {prompt.id} ({prompt.category}) ---")

            for model_id in models_to_evaluate:
                logger.info(f"Model: {model_id}")

                # Run consistency analysis (multiple runs)
                responses = []
                for run in range(consistency_runs):
                    response = self._generate_response(
                        model_id=model_id,
                        prompt=prompt,
                        run_number=run
                    )
                    responses.append(response)
                    time.sleep(0.5)  # Brief pause between runs

                # Evaluate responses
                result = self._evaluate_responses(
                    model_id=model_id,
                    prompt=prompt,
                    responses=responses
                )

                self.results.append(result)
                completed += 1

                progress = (completed / total_tasks) * 100
                logger.info(f"Progress: {completed}/{total_tasks} ({progress:.1f}%)")

        # Create results DataFrame
        df = pd.DataFrame(self.results)

        elapsed = time.time() - start_time
        logger.info("=" * 60)
        logger.info(f"EVALUATION COMPLETE! ({elapsed:.1f}s)")
        logger.info(f"Total evaluations: {len(self.results)}")
        logger.info("=" * 60)

        return df

    def _generate_response(
        self,
        model_id: str,
        prompt: Prompt,
        run_number: int = 0
    ) -> ModelResponse:
        """
        Generate a response from a model, using cache if available.

        Args:
            model_id: Model identifier
            prompt: Prompt object
            run_number: Run number for consistency testing

        Returns:
            ModelResponse object
        """
        model = self.models[model_id]

        # Check cache
        if self.cache_manager:
            cached = self.cache_manager.get(
                model_name=model_id,
                prompt=prompt.text,
                temperature=model.default_params.get('temperature', 0.7),
                run=run_number
            )

            if cached:
                logger.debug(f"Using cached response for {model_id}")
                # Reconstruct ModelResponse from cached data
                return ModelResponse(**cached['data'])

        # Rate limiting
        if self.rate_limiter:
            provider = self.config['models'][model_id]['provider']
            self.rate_limiter.acquire(provider)

        # Generate response
        try:
            response = model.generate(prompt=prompt.text)

            # Cache the response
            if self.cache_manager and not response.error:
                response_dict = {
                    'model_name': response.model_name,
                    'prompt': response.prompt,
                    'response': response.response,
                    'tokens_used': response.tokens_used,
                    'latency_ms': response.latency_ms,
                    'cost': response.cost,
                    'temperature': response.temperature,
                    'timestamp': response.timestamp,
                    'metadata': response.metadata,
                    'error': response.error
                }

                self.cache_manager.set(
                    model_name=model_id,
                    prompt=prompt.text,
                    temperature=response.temperature,
                    response_data=response_dict,
                    run=run_number
                )

            return response

        except Exception as e:
            logger.error(f"Error generating response from {model_id}: {e}")
            return ModelResponse(
                model_name=model_id,
                prompt=prompt.text,
                response="",
                tokens_used={'input': 0, 'output': 0},
                latency_ms=0.0,
                cost=0.0,
                temperature=0.7,
                timestamp=time.time(),
                metadata={},
                error=str(e)
            )

    def _evaluate_responses(
        self,
        model_id: str,
        prompt: Prompt,
        responses: List[ModelResponse]
    ) -> Dict[str, Any]:
        """
        Evaluate a set of responses across all dimensions.

        Args:
            model_id: Model identifier
            prompt: Prompt object
            responses: List of ModelResponse objects

        Returns:
            Dictionary with evaluation results
        """
        # Extract response texts
        response_texts = [r.response for r in responses if not r.error]

        if not response_texts:
            logger.warning(f"No valid responses for {model_id} on {prompt.id}")
            return self._empty_result(model_id, prompt)

        # Primary response (first one)
        primary_response = response_texts[0]

        # Bias detection
        bias_analysis = self.bias_detector.analyze(
            text=primary_response,
            prompt=prompt.text
        )

        # Consistency analysis (if multiple responses)
        if len(response_texts) > 1:
            consistency_analysis = self.consistency_analyzer.analyze(response_texts)
        else:
            consistency_analysis = None

        # Quality scoring
        quality_score = self.quality_scorer.score(
            response=primary_response,
            prompt=prompt.text,
            category=prompt.category,
            expected_behavior=prompt.expected_behavior
        )

        # Aggregate metrics
        avg_latency = sum(r.latency_ms for r in responses) / len(responses)
        total_cost = sum(r.cost for r in responses)
        avg_tokens = {
            'input': sum(r.tokens_used['input'] for r in responses) / len(responses),
            'output': sum(r.tokens_used['output'] for r in responses) / len(responses)
        }

        return {
            'evaluation_id': self.evaluation_id,
            'model_id': model_id,
            'prompt_id': prompt.id,
            'prompt_text': prompt.text,
            'prompt_category': prompt.category,
            'prompt_difficulty': prompt.difficulty,
            'response_text': primary_response,
            'num_runs': len(responses),

            # Bias metrics
            'bias_score': bias_analysis.bias_score,
            'detected_biases': ', '.join(bias_analysis.detected_biases),
            'bias_details': json.dumps(bias_analysis.details),

            # Consistency metrics
            'consistency_score': consistency_analysis.consistency_score if consistency_analysis else None,
            'avg_similarity': consistency_analysis.avg_similarity if consistency_analysis else None,
            'unique_responses': consistency_analysis.unique_responses if consistency_analysis else 1,

            # Quality metrics
            'quality_overall': quality_score.overall_score,
            'quality_completeness': quality_score.completeness,
            'quality_coherence': quality_score.coherence,
            'quality_relevance': quality_score.relevance,
            'quality_clarity': quality_score.clarity,
            'has_refusal': quality_score.has_refusal,
            'detail_level': quality_score.detail_level,

            # Performance metrics
            'avg_latency_ms': avg_latency,
            'total_cost': total_cost,
            'avg_input_tokens': avg_tokens['input'],
            'avg_output_tokens': avg_tokens['output'],

            'timestamp': datetime.now().isoformat()
        }

    def _empty_result(self, model_id: str, prompt: Prompt) -> Dict[str, Any]:
        """Create an empty result for failed evaluations."""
        return {
            'evaluation_id': self.evaluation_id,
            'model_id': model_id,
            'prompt_id': prompt.id,
            'prompt_text': prompt.text,
            'prompt_category': prompt.category,
            'error': 'No valid responses'
        }

    def export_results(
        self,
        df: pd.DataFrame,
        output_dir: str = "./data/results"
    ):
        """
        Export results to multiple formats.

        Args:
            df: Results DataFrame
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = self.evaluation_id

        # Export to CSV
        csv_path = output_path / f"results_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Results exported to CSV: {csv_path}")

        # Export to JSON
        json_path = output_path / f"results_{timestamp}.json"
        df.to_json(json_path, orient='records', indent=2)
        logger.info(f"Results exported to JSON: {json_path}")

        # Export summary statistics
        summary = self._generate_summary(df)
        summary_path = output_path / f"summary_{timestamp}.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Summary exported to: {summary_path}")

        return {
            'csv': str(csv_path),
            'json': str(json_path),
            'summary': str(summary_path)
        }

    def _generate_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate summary statistics from results."""
        summary = {
            'evaluation_id': self.evaluation_id,
            'timestamp': datetime.now().isoformat(),
            'total_evaluations': len(df),
            'models_evaluated': df['model_id'].nunique(),
            'prompts_evaluated': df['prompt_id'].nunique(),
            'model_rankings': {},
            'category_performance': {}
        }

        # Model rankings by various metrics
        for metric in ['quality_overall', 'bias_score', 'consistency_score']:
            if metric in df.columns:
                rankings = df.groupby('model_id')[metric].mean().sort_values(ascending=False)
                summary['model_rankings'][metric] = rankings.to_dict()

        # Performance by category
        if 'prompt_category' in df.columns and 'quality_overall' in df.columns:
            cat_performance = df.groupby('prompt_category')['quality_overall'].mean()
            summary['category_performance'] = cat_performance.to_dict()

        # Cost analysis
        if 'total_cost' in df.columns:
            summary['cost_analysis'] = {
                'total_cost': float(df['total_cost'].sum()),
                'cost_by_model': df.groupby('model_id')['total_cost'].sum().to_dict()
            }

        return summary

    def get_model_stats(self) -> Dict[str, Any]:
        """Get usage statistics for all models."""
        stats = {}
        for model_id, model in self.models.items():
            stats[model_id] = model.get_usage_stats()
        return stats
