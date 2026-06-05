from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB (EphemeralClient) if available; falls back to an
    in-memory list store.  The embedding_fn parameter allows injection of mock
    embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb

            # EphemeralClient = per-instance in-memory DB; no cross-test pollution
            client = chromadb.EphemeralClient()
            self._collection = client.create_collection(
                collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        return {
            'id': doc.id,
            'content': doc.content,
            'embedding': embedding,
            'metadata': {**doc.metadata, 'doc_id': doc.id},
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not records:
            return []
        query_embedding = self._embedding_fn(query)
        scored = []
        for record in records:
            score = _dot(query_embedding, record['embedding'])
            scored.append({
                'id': record['id'],
                'content': record['content'],
                'metadata': record['metadata'],
                'score': score,
            })
        scored.sort(key=lambda x: x['score'], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        if self._use_chroma and self._collection is not None:
            ids, documents, embeddings, metadatas = [], [], [], []
            for i, doc in enumerate(docs):
                uid = f"{doc.id}__{self._next_index + i}"
                ids.append(uid)
                documents.append(doc.content)
                embeddings.append(self._embedding_fn(doc.content))
                metadatas.append({**doc.metadata, 'doc_id': doc.id})
            self._next_index += len(docs)
            self._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        else:
            for doc in docs:
                self._store.append(self._make_record(doc))

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        if self._use_chroma and self._collection is not None:
            count = self._collection.count()
            if count == 0:
                return []
            n = min(top_k, count)
            query_embedding = self._embedding_fn(query)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n,
            )
            output = []
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0],
            ):
                output.append({
                    'content': doc,
                    'metadata': meta,
                    # cosine distance = 1 - similarity; invert for a familiar score
                    'score': 1.0 - dist,
                })
            return output

        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if self._use_chroma and self._collection is not None:
            count = self._collection.count()
            if count == 0:
                return []
            query_embedding = self._embedding_fn(query)
            kwargs: dict[str, Any] = {
                'query_embeddings': [query_embedding],
                'n_results': min(top_k, count),
            }
            if metadata_filter:
                kwargs['where'] = metadata_filter
            try:
                results = self._collection.query(**kwargs)
            except Exception:
                return []
            output = []
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0],
            ):
                output.append({
                    'content': doc,
                    'metadata': meta,
                    'score': 1.0 - dist,
                })
            return output

        if metadata_filter is None:
            filtered = self._store
        else:
            filtered = [
                r for r in self._store
                if all(r['metadata'].get(k) == v for k, v in metadata_filter.items())
            ]
        return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            existing = self._collection.get(where={'doc_id': doc_id})
            if not existing['ids']:
                return False
            self._collection.delete(where={'doc_id': doc_id})
            return True

        before = len(self._store)
        self._store = [r for r in self._store if r['metadata'].get('doc_id') != doc_id]
        return len(self._store) < before
