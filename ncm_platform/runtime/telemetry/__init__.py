from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .knowledge_db import NCMKnowledgeDB

__all__ = ["NCMKnowledgeDB"]


def __getattr__(name: str):
    if name == "NCMKnowledgeDB":
        from .knowledge_db import NCMKnowledgeDB

        return NCMKnowledgeDB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
