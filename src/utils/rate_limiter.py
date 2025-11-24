"""
Rate Limiter for API Calls

Implements token bucket algorithm to ensure API rate limits are respected.
"""

import time
import logging
from threading import Lock
from typing import Dict, Optional
from collections import deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter for API calls.

    Ensures that API requests don't exceed specified rate limits,
    preventing rate limit errors and potential API blocks.
    """

    def __init__(self, requests_per_minute: int = 60):
        """
        Initialize rate limiter.

        Args:
            requests_per_minute: Maximum requests allowed per minute
        """
        self.requests_per_minute = requests_per_minute
        self.min_interval = 60.0 / requests_per_minute  # Seconds between requests
        self.last_request_time = 0.0
        self.lock = Lock()

        logger.info(
            f"RateLimiter initialized: {requests_per_minute} req/min "
            f"(min interval: {self.min_interval:.2f}s)"
        )

    def acquire(self, timeout: Optional[float] = None) -> bool:
        """
        Acquire permission to make a request, blocking if necessary.

        Args:
            timeout: Maximum time to wait in seconds (None = wait forever)

        Returns:
            True if permission acquired, False if timeout occurred
        """
        start_time = time.time()

        with self.lock:
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            time_to_wait = self.min_interval - time_since_last

            if time_to_wait > 0:
                # Check timeout
                if timeout is not None and time_to_wait > timeout:
                    logger.warning(
                        f"Rate limit timeout: need to wait {time_to_wait:.2f}s "
                        f"but timeout is {timeout:.2f}s"
                    )
                    return False

                # Wait for the required interval
                logger.debug(f"Rate limiting: waiting {time_to_wait:.2f}s...")
                time.sleep(time_to_wait)

            self.last_request_time = time.time()
            return True

    def __enter__(self):
        """Context manager entry."""
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        return False


class MultiModelRateLimiter:
    """
    Rate limiter that manages separate limits for different API providers.

    Useful when evaluating multiple models from different providers,
    each with their own rate limits.
    """

    def __init__(self, rate_limits: Dict[str, int]):
        """
        Initialize multi-model rate limiter.

        Args:
            rate_limits: Dictionary of {provider: requests_per_minute}

        Example:
            >>> limiter = MultiModelRateLimiter({
            ...     'openai': 60,
            ...     'anthropic': 50,
            ...     'huggingface': 100
            ... })
        """
        self.limiters = {
            provider: RateLimiter(rpm)
            for provider, rpm in rate_limits.items()
        }

        logger.info(
            f"MultiModelRateLimiter initialized with {len(self.limiters)} providers"
        )

    def acquire(self, provider: str, timeout: Optional[float] = None) -> bool:
        """
        Acquire permission for a specific provider.

        Args:
            provider: Provider name (e.g., 'openai', 'anthropic')
            timeout: Maximum wait time in seconds

        Returns:
            True if permission acquired, False if timeout or provider not found
        """
        if provider not in self.limiters:
            logger.warning(f"No rate limiter configured for provider: {provider}")
            return True  # Allow request if no limiter configured

        return self.limiters[provider].acquire(timeout)

    def get_limiter(self, provider: str) -> Optional[RateLimiter]:
        """
        Get the rate limiter for a specific provider.

        Args:
            provider: Provider name

        Returns:
            RateLimiter instance or None if not found
        """
        return self.limiters.get(provider)


class SlidingWindowRateLimiter:
    """
    Sliding window rate limiter implementation.

    More accurate than token bucket for bursty traffic patterns.
    Tracks actual request timestamps in a sliding window.
    """

    def __init__(self, requests_per_minute: int = 60, window_seconds: int = 60):
        """
        Initialize sliding window rate limiter.

        Args:
            requests_per_minute: Maximum requests in the window
            window_seconds: Size of the sliding window in seconds
        """
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self.request_times = deque()
        self.lock = Lock()

        logger.info(
            f"SlidingWindowRateLimiter initialized: "
            f"{requests_per_minute} req/{window_seconds}s"
        )

    def _clean_old_requests(self, current_time: float):
        """Remove request timestamps outside the sliding window."""
        cutoff_time = current_time - self.window_seconds

        while self.request_times and self.request_times[0] < cutoff_time:
            self.request_times.popleft()

    def acquire(self, timeout: Optional[float] = None) -> bool:
        """
        Acquire permission to make a request.

        Args:
            timeout: Maximum time to wait (None = wait forever)

        Returns:
            True if permission acquired, False if timeout
        """
        start_time = time.time()

        with self.lock:
            while True:
                current_time = time.time()

                # Clean old requests from window
                self._clean_old_requests(current_time)

                # Check if we can make a request
                if len(self.request_times) < self.requests_per_minute:
                    self.request_times.append(current_time)
                    return True

                # Calculate wait time
                oldest_request = self.request_times[0]
                wait_time = oldest_request + self.window_seconds - current_time

                # Check timeout
                if timeout is not None and (current_time - start_time + wait_time) > timeout:
                    logger.warning(f"Rate limit timeout after waiting {current_time - start_time:.2f}s")
                    return False

                # Wait and retry
                logger.debug(f"Rate limiting: waiting {wait_time:.2f}s...")
                time.sleep(min(wait_time, 1.0))  # Sleep in 1s increments

    def get_current_rate(self) -> float:
        """
        Get current request rate.

        Returns:
            Requests per minute in current window
        """
        with self.lock:
            current_time = time.time()
            self._clean_old_requests(current_time)
            return len(self.request_times) * (60.0 / self.window_seconds)
