"""
RAG Vector Store — ChromaDB-backed knowledge base for known VLSI bugs.

Provides:
1. Initialization and seeding from rag_corpus/known_bugs.json
2. Semantic similarity search for matching errors to past bugs
3. A LangGraph node (rag_lookup_node) for pipeline integration
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import get_config
from src.rag.embedder import get_embedding_pipeline
from src.state import RAGMatch

logger = logging.getLogger(__name__)

# Path to seed corpus relative to project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SEED_CORPUS_PATH = _PROJECT_ROOT / "rag_corpus" / "known_bugs.json"


class BugKnowledgeStore:
    """
    ChromaDB-backed vector store for known VLSI bug patterns.

    Stores bug descriptions, symptoms, root causes, and fix patterns
    as embedded vectors for semantic similarity search.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "vlsi_bugs",
    ):
        """
        Args:
            persist_dir: Directory for ChromaDB persistence.
            collection_name: Name of the ChromaDB collection.
        """
        config = get_config()
        self.persist_dir = persist_dir or config.rag.persist_dir
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._embedder = None

    @property
    def client(self):
        """Lazy-initialize ChromaDB client."""
        if self._client is None:
            try:
                import chromadb

                self._client = chromadb.PersistentClient(path=self.persist_dir)
                logger.info(f"ChromaDB initialized at {self.persist_dir}")
            except ImportError:
                logger.error(
                    "chromadb not installed. Install with: pip install chromadb"
                )
                raise
        return self._client

    @property
    def collection(self):
        """Get or create the bug patterns collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Known VLSI bug patterns for triage RAG"},
            )
        return self._collection

    @property
    def embedder(self):
        """Get the embedding pipeline."""
        if self._embedder is None:
            config = get_config()
            self._embedder = get_embedding_pipeline(config.rag.embedding_model)
        return self._embedder

    def seed_from_file(self, filepath: Optional[Path] = None) -> int:
        """
        Seed the vector store from a known_bugs.json file.

        Args:
            filepath: Path to the JSON file. Defaults to rag_corpus/known_bugs.json.

        Returns:
            Number of bug patterns added.
        """
        filepath = filepath or _SEED_CORPUS_PATH

        if not filepath.exists():
            logger.warning(f"Seed corpus not found: {filepath}")
            return 0

        with open(filepath, "r") as f:
            data = json.load(f)

        bugs = data.get("bugs", [])
        if not bugs:
            logger.warning("No bugs found in seed corpus")
            return 0

        # Check if already seeded
        if self.collection.count() >= len(bugs):
            logger.info(
                f"Collection already has {self.collection.count()} entries, "
                "skipping seed"
            )
            return self.collection.count()

        # Prepare documents for embedding
        documents = []
        metadatas = []
        ids = []

        for bug in bugs:
            # Combine all text fields for rich embedding
            doc_text = (
                f"{bug.get('description', '')} "
                f"Symptoms: {', '.join(bug.get('symptoms', []))}. "
                f"Root cause: {bug.get('root_cause', '')}. "
                f"Fix: {bug.get('fix_pattern', '')}. "
                f"Tags: {', '.join(bug.get('tags', []))}"
            )
            documents.append(doc_text)
            metadatas.append({
                "bug_id": bug.get("id", ""),
                "category": bug.get("category", ""),
                "description": bug.get("description", ""),
                "fix_pattern": bug.get("fix_pattern", ""),
                "rtl_module": bug.get("rtl_module", ""),
                "tags": json.dumps(bug.get("tags", [])),
            })
            ids.append(bug.get("id", f"BUG-{len(ids):03d}"))

        # Generate embeddings and add to collection
        embeddings = self.embedder.embed(documents)

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        logger.info(f"Seeded {len(bugs)} bug patterns into ChromaDB")
        return len(bugs)

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        min_similarity: float = 0.5,
    ) -> List[RAGMatch]:
        """
        Query the vector store for similar past bugs.

        Args:
            query_text: Description of the current error to match against.
            top_k: Number of top results to return.
            min_similarity: Minimum similarity threshold (0.0–1.0).

        Returns:
            List of RAGMatch objects sorted by similarity.
        """
        if self.collection.count() == 0:
            logger.warning("RAG store is empty — run seed_from_file() first")
            return []

        query_embedding = self.embedder.embed_single(query_text)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )

        matches = []
        if results and results.get("metadatas"):
            for i, metadata in enumerate(results["metadatas"][0]):
                # ChromaDB returns distances, convert to similarity
                distance = results["distances"][0][i] if results.get("distances") else 1.0
                similarity = max(0.0, 1.0 - distance)

                if similarity >= min_similarity:
                    tags = []
                    try:
                        tags = json.loads(metadata.get("tags", "[]"))
                    except (json.JSONDecodeError, TypeError):
                        pass

                    matches.append(RAGMatch(
                        bug_id=metadata.get("bug_id", f"BUG-{i}"),
                        similarity=round(similarity, 3),
                        description=metadata.get("description", ""),
                        fix_pattern=metadata.get("fix_pattern", ""),
                        category=metadata.get("category"),
                        tags=tags,
                    ))

        return sorted(matches, key=lambda m: m.similarity, reverse=True)


# ---------------------------------------------------------------------------
# LangGraph Node
# ---------------------------------------------------------------------------

def _to_dict(state) -> Dict[str, Any]:
    """Normalize state to a dict — handles both dict and Pydantic model."""
    if isinstance(state, dict):
        return state
    return state.model_dump()


def rag_lookup_node(state) -> Dict[str, Any]:
    """
    LangGraph node: Query RAG store for similar past bugs.

    Reads:  state["parsed_errors"]
    Writes: state["rag_matches"]
    """
    state = _to_dict(state)
    logger.info("🧠 RAG Lookup: searching knowledge base for similar bugs")

    parsed_errors = state.get("parsed_errors", [])
    if not parsed_errors:
        logger.warning("   No parsed errors to query against")
        return {"rag_matches": []}

    config = get_config()

    try:
        store = BugKnowledgeStore()

        # Ensure corpus is seeded
        store.seed_from_file()

        # Build query from top errors
        query_parts = []
        for e in parsed_errors[:5]:  # Use top 5 errors
            if isinstance(e, dict):
                query_parts.append(
                    f"{e.get('category', '')} {e.get('message', '')} "
                    f"{' '.join(e.get('signal_names', []))}"
                )
            else:
                query_parts.append(
                    f"{e.category} {e.message} {' '.join(e.signal_names)}"
                )

        query_text = " | ".join(query_parts)

        matches = store.query(
            query_text=query_text,
            top_k=config.rag.top_k,
            min_similarity=config.rag.similarity_threshold,
        )

        logger.info(f"   ✅ Found {len(matches)} similar past bugs")
        for m in matches:
            logger.info(f"      {m.bug_id} ({m.similarity:.0%}) — {m.description[:80]}")

        return {
            "rag_matches": [m.model_dump() for m in matches],
        }

    except Exception as e:
        logger.error(f"   RAG lookup failed: {e}")
        return {
            "rag_matches": [],
            "pipeline_errors": state.get("pipeline_errors", [])
            + [f"RAG lookup failed: {e}"],
        }
