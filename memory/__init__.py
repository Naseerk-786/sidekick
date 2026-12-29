"""Part 3 multimodal memory package: Hybrid Visual Knowledge Base (LanceDB + CPU embeddings)."""

from memory.visual_kb import (
    HybridCPUMultimodalEmbedder,
    VisualKBEntry,
    VisualKnowledgeBase,
)

__all__ = [
    "HybridCPUMultimodalEmbedder",
    "VisualKBEntry",
    "VisualKnowledgeBase",
]
