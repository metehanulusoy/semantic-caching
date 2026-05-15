"""semantic-caching — OpenAI-compatible semantic caching proxy."""

from importlib import metadata

try:
    __version__ = metadata.version("semantic-caching")
except metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+local"

__all__ = ["__version__"]
