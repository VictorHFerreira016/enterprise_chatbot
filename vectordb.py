import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.api import ClientAPI

logger = logging.getLogger(__name__)

def standardize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standardize metadata to types accepted by ChromaDB
    (only str, int, float, bool — no None, list, or dict).
    """
    standardized = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, dict)):
            standardized[key] = str(value)
        elif isinstance(value, (str, int, float, bool)):
            standardized[key] = value
        else:
            standardized[key] = str(value)
    return standardized

class VectorStoreManager:
    """Manages ChromaDB vector store operations."""

    def __init__(
        self,
        collection_name: str,
        persist_dir: Path,
        dimension: int
    ):
        """
        Initialize the vector store manager.

        Args:
            collection_name: ChromaDB collection name
            persist_dir: Directory where ChromaDB persists data
            dimension: Embedding dimension (used for validation)
        """
        self.collection_name = collection_name
        self.persist_dir = Path(persist_dir)
        self.dimension = dimension
        self.client: Optional[ClientAPI] = None
        self.collection = None

    def connect(self):
        """Connect to (or create) the ChromaDB collection."""
        try:
            self.persist_dir.mkdir(
                parents=True, 
                exist_ok=True
            )

            self.client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False)
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine"
                }
            )

            count = self.collection.count()
            logger.info(
                f"Connected to ChromaDB collection '{self.collection_name}'. "
                f"Total vectors: {count}"
            )

        except Exception as e:
            logger.error(f"Error connecting to ChromaDB: {e}")
            raise

    @staticmethod
    def text_to_id(text: str) -> str:
        """Generate a unique ID from text content."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def upsert_record(
        self,
        text: str,
        embedding: List[float],
        namespace: str,
        metadata: Dict[str, Any] = {}
    ):
        """
        Insert or update a single record.

        Args:
            text: Original text content
            embedding: Embedding vector
            namespace: Logical namespace (stored as metadata field)
            metadata: Additional metadata
        """
        if not self.collection:
            raise RuntimeError("Vector store not connected. Call connect() first.")

        try:
            vector_id = self.text_to_id(text)

            clean_metadata = standardize_metadata(metadata)
            clean_metadata["namespace"] = namespace

            self.collection.upsert(
                ids=[vector_id],
                embeddings=[embedding],
                documents=[text[:2000]],
                metadatas=[clean_metadata],
            )

            logger.debug(f"Record stored: {vector_id[:8]}... (namespace='{namespace}')")

        except Exception as e:
            logger.error(f"Error storing record: {e}")
            raise

    def upsert_batch(
        self,
        records: List[Dict[str, Any]],
        namespace: str,
        batch_size: int = 50
    ):
        """
        Insert multiple records in batches.

        Args:
            records: List of dicts with keys: text, embedding, metadata
            namespace: Logical namespace
            batch_size: Number of records per batch
        """
        if not self.collection:
            raise RuntimeError("Vector store not connected.")

        total = len(records)

        for i in range(0, total, batch_size):
            batch = records[i : i + batch_size]

            ids, embeddings, documents, metadatas = [], [], [], []

            for record in batch:
                vector_id = self.text_to_id(record["text"])
                clean_metadata = standardize_metadata(record.get("metadata", {}))
                clean_metadata["namespace"] = namespace

                ids.append(vector_id)
                embeddings.append(record["embedding"])
                documents.append(record["text"][:2000])
                metadatas.append(clean_metadata)

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

            logger.info(
                f"Batch {i // batch_size + 1}: {len(ids)} records inserted "
                f"(namespace='{namespace}')"
            )

    def search(
        self,
        query_embedding: List[float],
        namespace: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors within a namespace.

        Args:
            query_embedding: Query embedding vector
            namespace: Namespace to search in
            top_k: Number of results to return
            filter_metadata: Additional metadata filters

        Returns:
            List of results with id, score, and metadata
        """
        if not self.collection:
            raise RuntimeError("Vector store not connected.")

        try:
            where_filter: Dict[str, Any] = {
                "namespace": namespace
            }
            if filter_metadata:
                where_filter.update(filter_metadata)

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.collection.count() or 1),
                where=where_filter,
                include=["metadatas", "documents", "distances"],
            )

            formatted_results = []
            ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0] # type: ignore
            metadatas = results.get("metadatas", [[]])[0] # type: ignore

            for vec_id, distance, metadata in zip(ids, distances, metadatas):
                score = 1 - (distance / 2)

                formatted_results.append(
                    {
                        "id": vec_id,
                        "score": round(score, 4),
                        "metadata": metadata or {},
                    }
                )

            logger.info(f"Search returned {len(formatted_results)} results")
            return formatted_results

        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise

    def delete_by_namespace(self, namespace: str):
        """Remove all vectors in a given namespace."""
        if not self.collection:
            raise RuntimeError("Vector store not connected.")

        try:
            results = self.collection.get(where={
                "namespace": namespace
            })
            ids_to_delete = results.get("ids", [])

            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(
                    f"Deleted {len(ids_to_delete)} vectors from namespace '{namespace}'"
                )
            else:
                logger.info(f"No vectors found in namespace '{namespace}'")

        except Exception as e:
            logger.error(f"Error deleting namespace: {e}")
            raise

    def delete_by_ids(
            self, 
            ids: List[str], 
            namespace: str
        ):
        """Remove specific vectors by ID."""
        if not self.collection:
            raise RuntimeError("Vector store not connected.")

        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} records from namespace '{namespace}'")
        except Exception as e:
            logger.error(f"Error deleting records: {e}")
            raise

    def get_stats(self) -> Dict[str, Any]:
        """Return collection statistics."""
        if not self.collection:
            raise RuntimeError("Vector store not connected.")

        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_vectors": count,
            "persist_dir": str(self.persist_dir),
        }

    def is_ready(self) -> bool:
        """Check if the vector store is ready."""
        try:
            if self.collection:
                self.get_stats()
                return True
            return False
        except Exception:
            return False