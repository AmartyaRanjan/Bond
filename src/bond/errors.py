class BondError(Exception):
    """Base class."""

class StoreError(BondError):
    """A vector store backend failed."""

class LLMOutputError(BondError):
    """The model returned something unparseable."""

class MissingDependency(BondError, ImportError):
    """An optional extra is not installed."""
