from cachetools import TTLCache

from src.core.config import settings


state_cache = TTLCache(maxsize=10_000, ttl=settings.state_cache_ttl_seconds)
