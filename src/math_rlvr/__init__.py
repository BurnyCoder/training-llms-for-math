"""Global context: Top-level package metadata and lazy public exports for math_rlvr.

Local explanation: Exposes package version and main CLI helper without eagerly importing
heavy GPU/ML dependencies (PyTorch/TRL) when only CPU utilities or unit tests run.
"""

__version__ = "0.1.0"
