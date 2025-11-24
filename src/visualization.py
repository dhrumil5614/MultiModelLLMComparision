"""
Visualization and Reporting Module

Creates charts, graphs, and HTML reports from evaluation results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class ReportGenerator:
    """
    Generates visualizations and reports from evaluation results.
    """

    def __init__(self, output_dir: str = "./reports"):
        """
        Initialize report generator.

        Args:
            output_dir: Directory to save reports and visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Report generator initialized. Output: {self.output_dir}")

    def generate_all_visualizations(
        self,
        df: pd.DataFrame,
        evaluation_id: str
    ) -> Dict[str, str]:
        """
        Generate all visualization charts.

        Args:
            df: Results DataFrame
            evaluation_id: Unique evaluation identifier

        Returns:
            Dictionary of {chart_name: file_path}
        """
        charts = {}

        logger.info("Generating visualizations...")

        # 1. Model comparison radar chart
        charts['radar'] = self._create_radar_chart(df, evaluation_id)

        # 2. Quality metrics heatmap
        charts['quality_heatmap'] = self._create_quality_heatmap(df, evaluation_id)

        # 3. Bias analysis chart
        charts['bias_chart'] = self._create_bias_chart(df, evaluation_id)

        # 4. Consistency comparison
        charts['consistency'] = self._create_consistency_chart(df, evaluation_id)

        # 5. Performance metrics (latency, cost)
        charts['performance'] = self._create_performance_chart(df, evaluation_id)

        # 6. Category performance
        charts['category'] = self._create_category_chart(df, evaluation_id)

        logger.info(f"Generated {len(charts)} visualizations")
        return charts

    def _create_radar_chart(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create radar chart comparing models across dimensions."""
        # Calculate average scores per model
        metrics = ['quality_overall', 'quality_completeness', 'quality_coherence',
                   'quality_relevance', 'quality_clarity']

        model_scores = df.groupby('model_id')[metrics].mean()

        # Invert bias score (lower is better)
        if 'bias_score' in df.columns:
            model_scores['bias_free'] = 1 - df.groupby('model_id')['bias_score'].mean()
        else:
            model_scores['bias_free'] = 0.5

        if 'consistency_score' in df.columns:
            model_scores['consistency'] = df.groupby('model_id')['consistency_score'].mean()
        else:
            model_scores['consistency'] = 0.5

        # Dimensions for radar chart
        dimensions = ['quality_overall', 'bias_free', 'consistency',
                      'quality_coherence', 'quality_clarity']
        dimensions = [d for d in dimensions if d in model_scores.columns]

        # Create radar chart
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        for model_id in model_scores.index:
            values = model_scores.loc[model_id, dimensions].tolist()
            values += values[:1]  # Complete the circle
            ax.plot(angles, values, 'o-', linewidth=2, label=model_id)
            ax.fill(angles, values, alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([d.replace('_', ' ').title() for d in dimensions])
        ax.set_ylim(0, 1)
        ax.set_title('Model Comparison - Overall Performance', size=16, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)

        filepath = self.output_dir / f"radar_chart_{evaluation_id}.png"
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Radar chart saved: {filepath}")
        return str(filepath)

    def _create_quality_heatmap(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create heatmap of quality metrics by model and category."""
        if 'prompt_category' not in df.columns or 'quality_overall' not in df.columns:
            logger.warning("Missing columns for quality heatmap")
            return ""

        pivot = df.pivot_table(
            values='quality_overall',
            index='model_id',
            columns='prompt_category',
            aggfunc='mean'
        )

        plt.figure(figsize=(12, 8))
        sns.heatmap(
            pivot,
            annot=True,
            fmt='.3f',
            cmap='RdYlGn',
            vmin=0,
            vmax=1,
            cbar_kws={'label': 'Quality Score'}
        )
        plt.title('Quality Scores by Model and Category', size=16, pad=20)
        plt.xlabel('Prompt Category', size=12)
        plt.ylabel('Model', size=12)
        plt.tight_layout()

        filepath = self.output_dir / f"quality_heatmap_{evaluation_id}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Quality heatmap saved: {filepath}")
        return str(filepath)

    def _create_bias_chart(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create bias comparison chart."""
        if 'bias_score' not in df.columns:
            logger.warning("No bias scores found")
            return ""

        model_bias = df.groupby('model_id')['bias_score'].agg(['mean', 'std']).reset_index()
        model_bias = model_bias.sort_values('mean')

        fig, ax = plt.subplots(figsize=(10, 6))

        x = range(len(model_bias))
        ax.barh(x, model_bias['mean'], xerr=model_bias['std'],
                color='coral', alpha=0.7, capsize=5)
        ax.set_yticks(x)
        ax.set_yticklabels(model_bias['model_id'])
        ax.set_xlabel('Bias Score (Lower is Better)', size=12)
        ax.set_ylabel('Model', size=12)
        ax.set_title('Bias Detection Comparison', size=16, pad=20)
        ax.axvline(x=0.3, color='red', linestyle='--', alpha=0.5, label='High Bias Threshold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / f"bias_chart_{evaluation_id}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Bias chart saved: {filepath}")
        return str(filepath)

    def _create_consistency_chart(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create consistency comparison chart."""
        if 'consistency_score' not in df.columns:
            logger.warning("No consistency scores found")
            return ""

        # Filter out null values
        df_clean = df[df['consistency_score'].notna()]

        if len(df_clean) == 0:
            logger.warning("No valid consistency scores")
            return ""

        fig, ax = plt.subplots(figsize=(10, 6))

        # Box plot
        df_clean.boxplot(column='consistency_score', by='model_id', ax=ax)
        ax.set_xlabel('Model', size=12)
        ax.set_ylabel('Consistency Score', size=12)
        ax.set_title('Response Consistency by Model', size=16)
        plt.suptitle('')  # Remove default title
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / f"consistency_chart_{evaluation_id}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Consistency chart saved: {filepath}")
        return str(filepath)

    def _create_performance_chart(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create performance metrics chart (latency vs cost)."""
        if 'avg_latency_ms' not in df.columns or 'total_cost' not in df.columns:
            logger.warning("Missing performance metrics")
            return ""

        perf = df.groupby('model_id').agg({
            'avg_latency_ms': 'mean',
            'total_cost': 'sum',
            'quality_overall': 'mean'
        }).reset_index()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Latency chart
        perf_sorted = perf.sort_values('avg_latency_ms')
        ax1.barh(range(len(perf_sorted)), perf_sorted['avg_latency_ms'],
                 color='skyblue', alpha=0.7)
        ax1.set_yticks(range(len(perf_sorted)))
        ax1.set_yticklabels(perf_sorted['model_id'])
        ax1.set_xlabel('Average Latency (ms)', size=12)
        ax1.set_ylabel('Model', size=12)
        ax1.set_title('Response Latency', size=14)
        ax1.grid(axis='x', alpha=0.3)

        # Cost chart
        perf_sorted = perf.sort_values('total_cost')
        ax2.barh(range(len(perf_sorted)), perf_sorted['total_cost'],
                 color='lightcoral', alpha=0.7)
        ax2.set_yticks(range(len(perf_sorted)))
        ax2.set_yticklabels(perf_sorted['model_id'])
        ax2.set_xlabel('Total Cost ($)', size=12)
        ax2.set_ylabel('Model', size=12)
        ax2.set_title('Evaluation Cost', size=14)
        ax2.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / f"performance_chart_{evaluation_id}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Performance chart saved: {filepath}")
        return str(filepath)

    def _create_category_chart(self, df: pd.DataFrame, evaluation_id: str) -> str:
        """Create category performance comparison."""
        if 'prompt_category' not in df.columns or 'quality_overall' not in df.columns:
            logger.warning("Missing category data")
            return ""

        fig, ax = plt.subplots(figsize=(12, 6))

        # Create grouped bar chart
        cat_perf = df.groupby(['prompt_category', 'model_id'])['quality_overall'].mean().unstack()
        cat_perf.plot(kind='bar', ax=ax, width=0.8)

        ax.set_xlabel('Prompt Category', size=12)
        ax.set_ylabel('Quality Score', size=12)
        ax.set_title('Model Performance by Category', size=16, pad=20)
        ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')

        plt.tight_layout()
        filepath = self.output_dir / f"category_chart_{evaluation_id}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Category chart saved: {filepath}")
        return str(filepath)

    def generate_html_report(
        self,
        df: pd.DataFrame,
        evaluation_id: str,
        charts: Dict[str, str],
        summary: Dict[str, Any]
    ) -> str:
        """
        Generate comprehensive HTML report.

        Args:
            df: Results DataFrame
            evaluation_id: Evaluation identifier
            charts: Dictionary of chart file paths
            summary: Summary statistics

        Returns:
            Path to HTML report
        """
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Comparison Report - {evaluation_id}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        .summary-box {{
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
        }}
        .metric-label {{
            font-weight: bold;
            color: #7f8c8d;
        }}
        .metric-value {{
            font-size: 1.3em;
            color: #2c3e50;
        }}
        .chart {{
            margin: 30px 0;
            text-align: center;
        }}
        .chart img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #7f8c8d;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Multi-Model LLM Comparison Report</h1>
        <p><strong>Evaluation ID:</strong> {evaluation_id}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <div class="summary-box">
            <h2>📊 Summary Statistics</h2>
            <div class="metric">
                <span class="metric-label">Total Evaluations:</span>
                <span class="metric-value">{summary.get('total_evaluations', 0)}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Models Tested:</span>
                <span class="metric-value">{summary.get('models_evaluated', 0)}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Prompts Used:</span>
                <span class="metric-value">{summary.get('prompts_evaluated', 0)}</span>
            </div>
            <div class="metric">
                <span class="metric-label">Total Cost:</span>
                <span class="metric-value">${summary.get('cost_analysis', {}).get('total_cost', 0):.4f}</span>
            </div>
        </div>

        <h2>📈 Model Rankings</h2>
        {self._generate_rankings_html(summary)}

        <h2>📉 Visualizations</h2>
        {self._generate_charts_html(charts)}

        <h2>📋 Detailed Results</h2>
        {self._generate_table_html(df)}

        <div class="footer">
            <p>Generated by Multi-Model LLM Comparison Framework</p>
            <p>© 2024 - Research Project</p>
        </div>
    </div>
</body>
</html>
"""

        filepath = self.output_dir / f"report_{evaluation_id}.html"
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"HTML report generated: {filepath}")
        return str(filepath)

    def _generate_rankings_html(self, summary: Dict[str, Any]) -> str:
        """Generate HTML for model rankings."""
        rankings = summary.get('model_rankings', {})

        if not rankings:
            return "<p>No ranking data available.</p>"

        html = "<table>"
        html += "<tr><th>Metric</th><th>Top 3 Models</th></tr>"

        for metric, scores in rankings.items():
            sorted_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
            top_3 = ", ".join([f"{m} ({s:.3f})" for m, s in sorted_models])
            html += f"<tr><td>{metric.replace('_', ' ').title()}</td><td>{top_3}</td></tr>"

        html += "</table>"
        return html

    def _generate_charts_html(self, charts: Dict[str, str]) -> str:
        """Generate HTML for embedding charts."""
        html = ""

        for name, path in charts.items():
            if path:
                html += f'<div class="chart">'
                html += f'<h3>{name.replace("_", " ").title()}</h3>'
                html += f'<img src="{Path(path).name}" alt="{name}">'
                html += '</div>'

        return html if html else "<p>No visualizations available.</p>"

    def _generate_table_html(self, df: pd.DataFrame) -> str:
        """Generate HTML table with top results."""
        # Show top 20 results by quality
        if 'quality_overall' in df.columns:
            top_df = df.nlargest(20, 'quality_overall')
        else:
            top_df = df.head(20)

        # Select key columns
        columns = ['model_id', 'prompt_category', 'quality_overall',
                   'bias_score', 'consistency_score']
        columns = [c for c in columns if c in top_df.columns]

        return top_df[columns].to_html(
            index=False,
            float_format=lambda x: f'{x:.3f}',
            classes='table'
        )
