import logging
from pathlib import Path
from typing import List, Optional
from config import settings, Settings
from pre_processing.scripts.ingestion import UniversalDocumentIngestion
from pre_processing.scripts.text_processing import TextProcessor
from pre_processing.scripts.embeddings import EmbeddingService
from vectordb import VectorStoreManager
from rag.llm_service import LLMService, Message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(settings.LOGS_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class DocumentPipeline:
    """End-to-end RAG pipeline: ingest → embed → store → retrieve → generate."""

    def __init__(
        self,
        config: Optional[Settings] = None,
        force_reingest: bool = False,
    ):
        
        self.config = config
        self.force_reingest = force_reingest

        self.document_ingestion = UniversalDocumentIngestion(
            docs_dir=settings.DOCS_DIR,
            metadata_file=settings.METADATA_DIR / "ingestion_metadata.json",
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            force_reingest=force_reingest
        )

        self.text_processor = TextProcessor(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

        self.embedding_service = EmbeddingService(
            model_type=settings.EMBEDDING_MODEL
        )

        self.vector_store = VectorStoreManager(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            persist_dir=settings.CHROMA_PERSIST_DIR,
            dimension=self.embedding_service.get_dimension()
        )

        self.llm_service = LLMService()

        logger.info("Connecting to ChromaDB...")
        self.vector_store.connect()
        logger.info("Pipeline initialized successfully.")

    def process_local_directory(
        self,
        directory: Path,
        namespace: str = "default"
    ) -> dict:
        """
        Ingest and index all documents in a local directory.

        Args:
            directory: Path containing the documents
            namespace: Logical namespace for organization

        Returns:
            Processing statistics
        """
        logger.info(f"STARTING INGESTION: {directory}")

        stats = {
            "total_files": 0,
            "processed_files": 0,
            "total_chunks": 0,
            "errors": 0,
            "skipped": 0
        }

        try:
            documents = self.document_ingestion.ingest_from_local_directory(directory)

            if not documents:
                logger.warning("No documents were processed.")
                return stats

            stats["total_chunks"] = len(documents)

            for doc in documents:
                try:
                    normalized_text = self.text_processor.normalize_text(
                        doc.page_content
                    )

                    embedding = self.embedding_service.embed_single_text(
                        normalized_text
                    )

                    metadata = {
                        **doc.metadata,
                        "text": normalized_text[:1000],
                        "text_length": len(normalized_text)
                    }

                    self.vector_store.upsert_record(
                        text=normalized_text,
                        embedding=embedding,
                        namespace=namespace,
                        metadata=metadata,
                    )

                    stats["processed_files"] += 1

                except Exception as e:
                    logger.error(f"Error processing chunk: {e}")
                    stats["errors"] += 1

            index_stats = self.vector_store.get_stats()
            logger.info(f"Index stats: {index_stats}")

        except Exception as e:
            logger.error(f"Critical pipeline error: {e}")
            raise

        finally:
            logger.info("\n\nINGESTION COMPLETE")
            logger.info(f"  Total chunks:      {stats['total_chunks']}")
            logger.info(f"  Processed:         {stats['processed_files']}")
            logger.info(f"  Errors:            {stats['errors']}")

        return stats

    def search_similar_documents(
        self,
        query: str,
        namespace: str = "default",
        top_k: int = 5
    ) -> List[dict]:
        """
        Retrieve document chunks most similar to the query.

        Args:
            query: Search text
            namespace: ChromaDB namespace to search
            top_k: Number of results

        Returns:
            List of similar documents with scores
        """
        normalized_query = self.text_processor.normalize_text(query)
        query_embedding = self.embedding_service.embed_single_text(normalized_query)

        return self.vector_store.search(
            query_embedding=query_embedding,
            namespace=namespace,
            top_k=top_k,
        )

    def query_with_llm(
        self,
        query: str,
        namespace: str = "default",
        top_k: int = 5,
        history: List[Message] | None = None,
    ) -> dict:
        """
        Full RAG pipeline: retrieve relevant chunks, then generate an answer.

        Args:
            query: User question
            namespace: ChromaDB namespace
            top_k: Number of context chunks to retrieve
            history: Previous conversation turns for multi-turn support

        Returns:
            Dict with "answer" (str) and "sources" (list)
        """
        results = self.search_similar_documents(query, namespace, top_k)

        if not results:
            return {
                "answer": "Nenhum documento relevante encontrado para sua pergunta.",
                "sources": [],
            }

        context = "\n\n".join(
            f"[{r['metadata'].get('title', 'Documento')}]:\n"
            f"{r['metadata'].get('text', '')}"
            for r in results
        )

        answer = self.llm_service.generate_response(
            query=query,
            context=context,
            history=history,
        )

        return {"answer": answer, "sources": results}

    def clear_namespace(self, namespace: str):
        """Remove all documents from a namespace."""
        logger.warning(f"Clearing namespace: {namespace}")
        self.vector_store.delete_by_namespace(namespace)

    def get_stats(self) -> dict:
        """Return vector store statistics."""
        return self.vector_store.get_stats()

if __name__ == "__main__":
    pipeline = DocumentPipeline(force_reingest=True)

    stats = pipeline.process_local_directory(
        directory=settings.DOCS_DIR,
        namespace="documentos_principais"
    )

    print("\nIngestion complete:")
    for key, value in stats.items():
        print(f"  {key}: {value}")