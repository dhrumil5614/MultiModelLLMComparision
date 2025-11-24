"""
Cache Manager for LLM Responses

Implements a disk-based caching system to avoid redundant API calls
and save costs during repeated evaluations.
"""

import os
import json
import hashlib
import logging
from typing import Optional, Any, Dict
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class CacheManager:
    """
    Manages caching of LLM responses to disk.

    Uses SHA-256 hashing of (model_name, prompt, temperature) as cache keys
    to uniquely identify requests.
    """

    def __init__(self, cache_dir: str = "./data/cache", enabled: bool = True):
        """
        Initialize cache manager.

        Args:
            cache_dir: Directory to store cache files
            enabled: Whether caching is enabled
        """
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.cache_hits = 0
        self.cache_misses = 0

        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cache initialized at: {self.cache_dir}")

    def _generate_cache_key(
        self,
        model_name: str,
        prompt: str,
        temperature: float,
        **kwargs
    ) -> str:
        """
        Generate a unique cache key for a request.

        Args:
            model_name: Name of the model
            prompt: Input prompt
            temperature: Temperature parameter
            **kwargs: Additional parameters to include in key

        Returns:
            SHA-256 hash as cache key
        """
        # Create deterministic string representation
        key_components = {
            'model': model_name,
            'prompt': prompt,
            'temperature': temperature,
            **kwargs
        }

        # Sort keys for consistency
        key_str = json.dumps(key_components, sort_keys=True)

        # Generate hash
        return hashlib.sha256(key_str.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """
        Get file path for a cache key.

        Args:
            cache_key: Cache key hash

        Returns:
            Path to cache file
        """
        # Use first 2 characters for subdirectory to avoid too many files in one dir
        subdir = cache_key[:2]
        cache_subdir = self.cache_dir / subdir
        cache_subdir.mkdir(exist_ok=True)

        return cache_subdir / f"{cache_key}.json"

    def get(
        self,
        model_name: str,
        prompt: str,
        temperature: float,
        **kwargs
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve a cached response.

        Args:
            model_name: Name of the model
            prompt: Input prompt
            temperature: Temperature parameter
            **kwargs: Additional parameters

        Returns:
            Cached response data or None if not found
        """
        if not self.enabled:
            return None

        cache_key = self._generate_cache_key(model_name, prompt, temperature, **kwargs)
        cache_path = self._get_cache_path(cache_key)

        if cache_path.exists():
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cached_data = json.load(f)

                self.cache_hits += 1
                logger.debug(f"Cache HIT for {model_name}: {cache_key[:8]}...")
                return cached_data

            except Exception as e:
                logger.warning(f"Error reading cache file {cache_path}: {e}")
                return None

        self.cache_misses += 1
        logger.debug(f"Cache MISS for {model_name}: {cache_key[:8]}...")
        return None

    def set(
        self,
        model_name: str,
        prompt: str,
        temperature: float,
        response_data: Dict[str, Any],
        **kwargs
    ) -> bool:
        """
        Store a response in cache.

        Args:
            model_name: Name of the model
            prompt: Input prompt
            temperature: Temperature parameter
            response_data: Response data to cache
            **kwargs: Additional parameters

        Returns:
            True if successfully cached, False otherwise
        """
        if not self.enabled:
            return False

        cache_key = self._generate_cache_key(model_name, prompt, temperature, **kwargs)
        cache_path = self._get_cache_path(cache_key)

        try:
            # Add metadata
            cache_entry = {
                'cached_at': datetime.now().isoformat(),
                'cache_key': cache_key,
                'model_name': model_name,
                'data': response_data
            }

            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(cache_entry, f, indent=2, ensure_ascii=False)

            logger.debug(f"Cached response for {model_name}: {cache_key[:8]}...")
            return True

        except Exception as e:
            logger.error(f"Error writing cache file {cache_path}: {e}")
            return False

    def clear(self) -> int:
        """
        Clear all cached responses.

        Returns:
            Number of files deleted
        """
        if not self.enabled or not self.cache_dir.exists():
            return 0

        count = 0
        for cache_file in self.cache_dir.rglob("*.json"):
            try:
                cache_file.unlink()
                count += 1
            except Exception as e:
                logger.warning(f"Error deleting cache file {cache_file}: {e}")

        logger.info(f"Cleared {count} cache entries")
        return count

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        total_files = 0
        total_size = 0

        if self.cache_dir.exists():
            for cache_file in self.cache_dir.rglob("*.json"):
                total_files += 1
                total_size += cache_file.stat().st_size

        hit_rate = self.cache_hits / max(self.cache_hits + self.cache_misses, 1)

        return {
            'enabled': self.enabled,
            'cache_dir': str(self.cache_dir),
            'total_entries': total_files,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': round(hit_rate, 3)
        }

    def __str__(self) -> str:
        stats = self.get_stats()
        return (
            f"CacheManager(enabled={stats['enabled']}, "
            f"entries={stats['total_entries']}, "
            f"hit_rate={stats['hit_rate']:.1%})"
        )
