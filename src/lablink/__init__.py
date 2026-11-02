"""LabLink: retrieval-augmented mapping of free-text lab items to LOINC.

Pipeline stages, each its own module: normalize -> catalog -> retrieve ->
rerank -> adjudicate -> evaluate -> review, with db as the shared store.
"""

__version__ = "0.1.0"
