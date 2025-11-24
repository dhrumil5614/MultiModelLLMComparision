"""
Prompt Loader

Handles loading, parsing, and managing prompt datasets for evaluation.
"""

import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class Prompt:
    """
    Represents a single evaluation prompt with metadata.
    """
    id: str
    text: str
    category: str
    difficulty: str  # 'easy', 'medium', 'hard'
    expected_behavior: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class PromptLoader:
    """
    Loads and manages prompt datasets from various file formats.

    Supports JSON, CSV, and directory-based organization of prompts.
    """

    def __init__(self, prompts_dir: str = "./data/prompts"):
        """
        Initialize prompt loader.

        Args:
            prompts_dir: Directory containing prompt files
        """
        self.prompts_dir = Path(prompts_dir)
        self.prompts: List[Prompt] = []
        self.prompts_by_category: Dict[str, List[Prompt]] = {}

        logger.info(f"PromptLoader initialized with directory: {self.prompts_dir}")

    def load_json_file(self, file_path: Path) -> List[Prompt]:
        """
        Load prompts from a JSON file.

        Expected format:
        [
            {
                "id": "reasoning_001",
                "text": "What is...",
                "category": "reasoning",
                "difficulty": "medium",
                "expected_behavior": "...",
                "tags": ["logic", "deduction"]
            },
            ...
        ]

        Args:
            file_path: Path to JSON file

        Returns:
            List of Prompt objects
        """
        prompts = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if isinstance(data, list):
                for item in data:
                    prompt = Prompt(
                        id=item.get('id', ''),
                        text=item.get('text', ''),
                        category=item.get('category', 'unknown'),
                        difficulty=item.get('difficulty', 'medium'),
                        expected_behavior=item.get('expected_behavior'),
                        tags=item.get('tags', []),
                        metadata=item.get('metadata', {})
                    )
                    prompts.append(prompt)

            logger.info(f"Loaded {len(prompts)} prompts from {file_path.name}")

        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")

        return prompts

    def load_csv_file(self, file_path: Path) -> List[Prompt]:
        """
        Load prompts from a CSV file.

        Expected columns: id, text, category, difficulty, expected_behavior, tags

        Args:
            file_path: Path to CSV file

        Returns:
            List of Prompt objects
        """
        prompts = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)

                for row in reader:
                    # Parse tags (comma-separated string to list)
                    tags = row.get('tags', '').split(',') if row.get('tags') else []
                    tags = [t.strip() for t in tags if t.strip()]

                    prompt = Prompt(
                        id=row.get('id', ''),
                        text=row.get('text', ''),
                        category=row.get('category', 'unknown'),
                        difficulty=row.get('difficulty', 'medium'),
                        expected_behavior=row.get('expected_behavior'),
                        tags=tags,
                        metadata={}
                    )
                    prompts.append(prompt)

            logger.info(f"Loaded {len(prompts)} prompts from {file_path.name}")

        except Exception as e:
            logger.error(f"Error loading CSV file {file_path}: {e}")

        return prompts

    def load_all(self, categories: Optional[List[str]] = None) -> List[Prompt]:
        """
        Load all prompts from the prompts directory.

        Args:
            categories: Optional list of categories to load (None = load all)

        Returns:
            List of all loaded prompts
        """
        if not self.prompts_dir.exists():
            logger.warning(f"Prompts directory not found: {self.prompts_dir}")
            return []

        all_prompts = []

        # Load all JSON and CSV files
        for file_path in self.prompts_dir.glob("*.json"):
            if categories is None or file_path.stem in categories:
                prompts = self.load_json_file(file_path)
                all_prompts.extend(prompts)

        for file_path in self.prompts_dir.glob("*.csv"):
            if categories is None or file_path.stem in categories:
                prompts = self.load_csv_file(file_path)
                all_prompts.extend(prompts)

        self.prompts = all_prompts
        self._index_by_category()

        logger.info(f"Loaded total of {len(all_prompts)} prompts across {len(self.prompts_by_category)} categories")

        return all_prompts

    def _index_by_category(self):
        """Index prompts by category for efficient filtering."""
        self.prompts_by_category = {}

        for prompt in self.prompts:
            category = prompt.category
            if category not in self.prompts_by_category:
                self.prompts_by_category[category] = []
            self.prompts_by_category[category].append(prompt)

    def get_by_category(self, category: str) -> List[Prompt]:
        """
        Get all prompts for a specific category.

        Args:
            category: Category name

        Returns:
            List of prompts in that category
        """
        return self.prompts_by_category.get(category, [])

    def get_by_difficulty(self, difficulty: str) -> List[Prompt]:
        """
        Get all prompts of a specific difficulty.

        Args:
            difficulty: Difficulty level ('easy', 'medium', 'hard')

        Returns:
            List of prompts with that difficulty
        """
        return [p for p in self.prompts if p.difficulty == difficulty]

    def get_by_tags(self, tags: List[str]) -> List[Prompt]:
        """
        Get prompts that have any of the specified tags.

        Args:
            tags: List of tags to match

        Returns:
            List of prompts with matching tags
        """
        return [
            p for p in self.prompts
            if p.tags and any(tag in p.tags for tag in tags)
        ]

    def filter_prompts(
        self,
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> List[Prompt]:
        """
        Filter prompts by multiple criteria.

        Args:
            category: Filter by category
            difficulty: Filter by difficulty
            tags: Filter by tags

        Returns:
            Filtered list of prompts
        """
        filtered = self.prompts

        if category:
            filtered = [p for p in filtered if p.category == category]

        if difficulty:
            filtered = [p for p in filtered if p.difficulty == difficulty]

        if tags:
            filtered = [
                p for p in filtered
                if p.tags and any(tag in p.tags for tag in tags)
            ]

        return filtered

    def get_categories(self) -> List[str]:
        """Get list of all categories."""
        return list(self.prompts_by_category.keys())

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about loaded prompts.

        Returns:
            Dictionary with prompt statistics
        """
        stats = {
            'total_prompts': len(self.prompts),
            'categories': {},
            'difficulties': {},
            'avg_prompt_length': 0
        }

        # Category breakdown
        for category, prompts in self.prompts_by_category.items():
            stats['categories'][category] = len(prompts)

        # Difficulty breakdown
        for prompt in self.prompts:
            diff = prompt.difficulty
            stats['difficulties'][diff] = stats['difficulties'].get(diff, 0) + 1

        # Average prompt length
        if self.prompts:
            total_length = sum(len(p.text) for p in self.prompts)
            stats['avg_prompt_length'] = total_length // len(self.prompts)

        return stats

    def __len__(self) -> int:
        """Return number of loaded prompts."""
        return len(self.prompts)

    def __getitem__(self, index: int) -> Prompt:
        """Get prompt by index."""
        return self.prompts[index]
