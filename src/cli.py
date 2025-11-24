#!/usr/bin/env python3
"""
Command-Line Interface for LLM Comparison Framework

Provides easy-to-use commands for running evaluations,
generating reports, and managing the framework.
"""

import argparse
import sys
import logging
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from main import EvaluationOrchestrator
from visualization import ReportGenerator


def setup_logging(verbose: bool = False):
    """Configure logging based on verbosity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def cmd_evaluate(args):
    """Run evaluation command."""
    print("=" * 70)
    print("🚀 LLM COMPARISON FRAMEWORK - EVALUATION")
    print("=" * 70)

    # Initialize orchestrator
    orchestrator = EvaluationOrchestrator(config_path=args.config)

    # Setup
    print("\n📋 Setting up evaluation environment...")
    orchestrator.setup(
        env_file=args.env_file,
        prompts_dir=args.prompts_dir
    )

    # Parse model list
    models = args.models.split(',') if args.models else None

    # Parse categories
    categories = args.categories.split(',') if args.categories else None

    # Run evaluation
    print("\n🔄 Running evaluation...")
    df = orchestrator.run_evaluation(
        model_ids=models,
        categories=categories,
        max_prompts=args.max_prompts,
        consistency_runs=args.consistency_runs,
        parallel=not args.no_parallel
    )

    # Export results
    print("\n💾 Exporting results...")
    output_files = orchestrator.export_results(df, output_dir=args.output_dir)

    print("\n✅ Evaluation complete!")
    print(f"   Results: {output_files['csv']}")
    print(f"   Summary: {output_files['summary']}")

    # Generate visualizations if requested
    if args.visualize:
        print("\n📊 Generating visualizations...")
        report_gen = ReportGenerator(output_dir=args.reports_dir)

        charts = report_gen.generate_all_visualizations(
            df=df,
            evaluation_id=orchestrator.evaluation_id
        )

        # Generate HTML report
        import json
        with open(output_files['summary'], 'r') as f:
            summary = json.load(f)

        html_report = report_gen.generate_html_report(
            df=df,
            evaluation_id=orchestrator.evaluation_id,
            charts=charts,
            summary=summary
        )

        print(f"   Report: {html_report}")

    # Print model statistics
    if args.show_stats:
        print("\n📈 Model Usage Statistics:")
        stats = orchestrator.get_model_stats()
        for model_id, model_stats in stats.items():
            print(f"\n   {model_id}:")
            for key, value in model_stats.items():
                print(f"      {key}: {value}")

    print("\n" + "=" * 70)
    print("✨ All done!")
    print("=" * 70)


def cmd_report(args):
    """Generate report from existing results."""
    print("=" * 70)
    print("📊 LLM COMPARISON FRAMEWORK - REPORT GENERATION")
    print("=" * 70)

    import pandas as pd
    import json

    # Load results
    print(f"\n📖 Loading results from: {args.results_file}")
    df = pd.read_csv(args.results_file)

    # Extract evaluation ID from filename
    evaluation_id = Path(args.results_file).stem.replace('results_', '')

    # Load summary if exists
    summary_file = Path(args.results_file).parent / f"summary_{evaluation_id}.json"
    if summary_file.exists():
        with open(summary_file, 'r') as f:
            summary = json.load(f)
    else:
        summary = {'evaluation_id': evaluation_id}

    # Generate visualizations
    print("\n📊 Generating visualizations...")
    report_gen = ReportGenerator(output_dir=args.output_dir)

    charts = report_gen.generate_all_visualizations(
        df=df,
        evaluation_id=evaluation_id
    )

    # Generate HTML report
    print("\n📝 Creating HTML report...")
    html_report = report_gen.generate_html_report(
        df=df,
        evaluation_id=evaluation_id,
        charts=charts,
        summary=summary
    )

    print(f"\n✅ Report generated: {html_report}")
    print("=" * 70)


def cmd_list_models(args):
    """List available models."""
    import yaml

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    print("\n📋 Available Models:")
    print("=" * 70)

    for model_id, model_config in config.get('models', {}).items():
        provider = model_config.get('provider')
        model_name = model_config.get('model_name')
        cost = model_config.get('cost_per_1k_tokens', {})

        print(f"\n  🤖 {model_id}")
        print(f"     Provider: {provider}")
        print(f"     Model: {model_name}")
        print(f"     Cost (per 1k): Input ${cost.get('input', 0)}, Output ${cost.get('output', 0)}")

    print("\n" + "=" * 70)


def cmd_list_prompts(args):
    """List available prompts."""
    from utils import PromptLoader

    loader = PromptLoader(prompts_dir=args.prompts_dir)
    loader.load_all()

    stats = loader.get_stats()

    print("\n📋 Prompt Statistics:")
    print("=" * 70)
    print(f"\n  Total Prompts: {stats['total_prompts']}")
    print(f"  Average Length: {stats['avg_prompt_length']} characters")

    print("\n  By Category:")
    for category, count in stats['categories'].items():
        print(f"    - {category}: {count} prompts")

    print("\n  By Difficulty:")
    for difficulty, count in stats['difficulties'].items():
        print(f"    - {difficulty}: {count} prompts")

    print("\n" + "=" * 70)


def cmd_clear_cache(args):
    """Clear the response cache."""
    from utils import CacheManager

    cache = CacheManager(cache_dir=args.cache_dir, enabled=True)
    stats_before = cache.get_stats()

    print("\n🗑️  Clearing cache...")
    print(f"   Current entries: {stats_before['total_entries']}")
    print(f"   Current size: {stats_before['total_size_mb']} MB")

    deleted = cache.clear()

    print(f"\n✅ Cleared {deleted} cache entries")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Multi-Model LLM Comparison Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full evaluation on all models
  %(prog)s evaluate

  # Evaluate specific models on specific categories
  %(prog)s evaluate --models gpt-4,claude-3-opus --categories reasoning,coding

  # Generate report from existing results
  %(prog)s report --results-file data/results/results_20240101_120000.csv

  # List available models
  %(prog)s list-models

  # Clear cache
  %(prog)s clear-cache
        """
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Run LLM evaluation')
    eval_parser.add_argument(
        '--config',
        default='./config/model_config.yaml',
        help='Path to model configuration file'
    )
    eval_parser.add_argument(
        '--env-file',
        default='./config/.env',
        help='Path to .env file with API keys'
    )
    eval_parser.add_argument(
        '--prompts-dir',
        default='./data/prompts',
        help='Directory containing prompt files'
    )
    eval_parser.add_argument(
        '--models',
        help='Comma-separated list of model IDs to evaluate (default: all)'
    )
    eval_parser.add_argument(
        '--categories',
        help='Comma-separated list of prompt categories (default: all)'
    )
    eval_parser.add_argument(
        '--max-prompts',
        type=int,
        help='Maximum prompts per category (default: all)'
    )
    eval_parser.add_argument(
        '--consistency-runs',
        type=int,
        default=3,
        help='Number of runs per prompt for consistency analysis (default: 3)'
    )
    eval_parser.add_argument(
        '--no-parallel',
        action='store_true',
        help='Disable parallel execution'
    )
    eval_parser.add_argument(
        '--output-dir',
        default='./data/results',
        help='Output directory for results'
    )
    eval_parser.add_argument(
        '--reports-dir',
        default='./reports',
        help='Output directory for reports'
    )
    eval_parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualizations and HTML report'
    )
    eval_parser.add_argument(
        '--show-stats',
        action='store_true',
        help='Show model usage statistics'
    )
    eval_parser.set_defaults(func=cmd_evaluate)

    # Report command
    report_parser = subparsers.add_parser('report', help='Generate report from results')
    report_parser.add_argument(
        '--results-file',
        required=True,
        help='Path to results CSV file'
    )
    report_parser.add_argument(
        '--output-dir',
        default='./reports',
        help='Output directory for report'
    )
    report_parser.set_defaults(func=cmd_report)

    # List models command
    list_models_parser = subparsers.add_parser('list-models', help='List available models')
    list_models_parser.add_argument(
        '--config',
        default='./config/model_config.yaml',
        help='Path to model configuration file'
    )
    list_models_parser.set_defaults(func=cmd_list_models)

    # List prompts command
    list_prompts_parser = subparsers.add_parser('list-prompts', help='List available prompts')
    list_prompts_parser.add_argument(
        '--prompts-dir',
        default='./data/prompts',
        help='Directory containing prompt files'
    )
    list_prompts_parser.set_defaults(func=cmd_list_prompts)

    # Clear cache command
    cache_parser = subparsers.add_parser('clear-cache', help='Clear response cache')
    cache_parser.add_argument(
        '--cache-dir',
        default='./data/cache',
        help='Cache directory'
    )
    cache_parser.set_defaults(func=cmd_clear_cache)

    # Parse arguments
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Execute command
    if hasattr(args, 'func'):
        try:
            args.func(args)
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            sys.exit(1)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
