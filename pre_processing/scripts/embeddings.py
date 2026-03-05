from typing import List
import logging
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)

class EmbeddingService:
    """Manage text embeddings using SentenceTransformers"""
    
    MODEL = {
        'sbert': {
            'name': 'paraphrase-multilingual-MiniLM-L12-v2',
            'dimension': 384,
        }
    }
    
    def __init__(
            self, 
            model_type: str = settings.EMBEDDING_MODEL
        ):
        
        """
        Initialize EmbeddingService with specified model.
        
        Args:
            model_type: Type of the model
        """

        if model_type not in self.MODEL:
            raise ValueError(
                f"Model '{model_type}' not supported."
                f"Options: {list(self.MODEL.keys())}"
            )
        
        self.model_type = model_type
        self.model_config = self.MODEL[model_type]
        
        logger.info(f"Loading model: {self.model_config['name']}")

        self.model = SentenceTransformer(self.model_config['name'])

        logger.info("Model loaded successfully")
    
    @staticmethod
    def get_dimension() -> int:
        """Returns the dimension of the current model's embeddings"""
        return settings.EMBEDDING_DIMENSION
    
    def embed_single_text(self, text: str) -> List[float]:

        """
        Generate embedding for a single text
        
        Args:
            text: Text to generate embedding

        Returns:
            Embedding vector as a list
        """

        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return [0.0] * self.get_dimension()
        
        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            return embedding.tolist()
        
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        
        """
        Generate embeddings for multiple texts in batch
        
        Args:
            texts: List of texts to embed
            batch_size: Size of each batch
            show_progress: Show progress bar during embedding
            
        Returns:
            Lists of embedding vectors
        """

        if not texts:
            return []
        
        valid_texts = [t for t in texts if t and t.strip()]
        
        if len(valid_texts) != len(texts):
            logger.warning(
                f"{len(texts) - len(valid_texts)} empty texts ignored"
            )
        
        try:
            embeddings = self.model.encode(
                valid_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            return embeddings.tolist()
        
        except Exception as e:
            logger.error(f"Error generating embeddings in batch: {e}")
            raise
    
    def get_model_info(self) -> dict:
        """Retorna informações sobre o modelo atual"""
        return {
            'model_type': self.model_type,
            'model_name': self.model_config['name'],
            'dimension': self.model_config['dimension'],
        }