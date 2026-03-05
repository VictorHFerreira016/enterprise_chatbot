import re
import unicodedata
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
from pre_processing.scripts.ingestion import LOGS_DIR
from config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'document_ingestion.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class TextProcessor:
    """Process and clean text data for futher analysis."""
    
    def __init__(
            self, 
            chunk_size: int = settings.CHUNK_SIZE, 
            chunk_overlap: int = settings.CHUNK_OVERLAP
        ):
        
        """
        Initialize TextProcessor with text splitting parameters.
        
        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between chunks
        """

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    @staticmethod
    def normalize_text(text: str) -> str:

        """
        Normalize text by removing control characters and extra whitespace.
        
        Args:
            text: Original text
            
        Returns:
            Normalized text
        """

        if not text:
            return ""
        
        text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C')
        
        text = re.sub(r'\s+', ' ', text)
        
        text = text.strip()
        
        return text
    
    def split_into_chunks(self, text: str) -> List[str]:
        """
        Divide text into smaller chunks for processing.
        
        Args:
            text: Text to be split
            
        Returns:
            List of chunks
        """

        if not text:
            return []
        
        try:
            chunks = self.text_splitter.split_text(text)
            logger.debug(f"Text divided in {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Erro to divide text: {e}")
            return [text]
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing unwanted patterns.
        
        Args:
            text: Text to be cleaned
            
        Returns:
            Cleaned text
        """
        
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\(?\d{2}\)?\s?\d{4,5}-?\d{4}', '', text)
        text = self.normalize_text(text)
        
        return text