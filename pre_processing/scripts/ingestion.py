import hashlib
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
import PyPDF2
from docx import Document as DocxDocument
import pandas as pd
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import logging
from config import settings

PROJECT_ROOT = settings.BASE_DIR
LOGS_DIR = settings.LOGS_DIR
METADATA_DIR = settings.METADATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'document_ingestion.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

@dataclass
class DocumentMetadata:
    doc_id: str
    title: str
    source: str
    file_type: str
    size_bytes: int
    hash: str
    processed_at: str
    author: Optional[str] = None
    created_at: Optional[str] = None
    modified_at: Optional[str] = None
    url: Optional[str] = None
    tags: Optional[List[str]] = None

class DocumentProcessor:
    """Universal document processor for various formats"""
    
    @staticmethod
    def process_pdf(file_path: Path) -> str:
        """Extracts PDF text"""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n\n"
                return text.strip()
        except Exception as e:
            logger.error(f"Erro ao processar PDF {file_path}: {e}")
            return ""
    
    @staticmethod
    def process_docx(file_path: Path) -> str:
        """Extrai texto de DOCX"""
        try:
            doc = DocxDocument(str(file_path))
            text = "\n\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text.strip()
        except Exception as e:
            logger.error(f"Erro ao processar DOCX {file_path}: {e}")
            return ""
    
    @staticmethod
    def process_txt(file_path: Path) -> str:
        """Read text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read().strip()
    
    @staticmethod
    def process_csv(file_path: Path) -> str:
        """Convert CSV in text"""
        try:
            df = pd.read_csv(file_path)
            return df.to_string()
        except Exception as e:
            logger.error(f"Error to process CSV {file_path}: {e}")
            return ""
    
    @staticmethod
    def process_excel(file_path: Path) -> str:
        """Convert Excel in text"""
        try:
            df = pd.read_excel(file_path)
            return df.to_string()
        except Exception as e:
            logger.error(f"Erro ao processar Excel {file_path}: {e}")
            return ""
    
    @classmethod
    def process_file(cls, file_path: Path) -> str:
        """Detect type and process"""
        suffix = file_path.suffix.lower()
        
        processors = {
            '.pdf': cls.process_pdf,
            '.docx': cls.process_docx,
            '.doc': cls.process_docx,
            '.txt': cls.process_txt,
            '.md': cls.process_txt,
            '.csv': cls.process_csv,
            '.xlsx': cls.process_excel,
            '.xls': cls.process_excel,
        }
        
        processor = processors.get(suffix, cls.process_txt)
        return processor(file_path)

class UniversalDocumentIngestion:
    '''
    Universal document ingestion system supporting multiple formats
    '''

    SUPPORTED_TEXT_FORMATS = {
        '.txt',
        '.md',
        '.csv',
        '.json',
        '.xml',
        '.html'
    }

    SUPPORTED_PDF_FORMATS = {'.pdf'}

    SUPPORTED_DOC_FORMATS = {'.docx', '.doc'}
    
    def __init__(
            self, 
            docs_dir: Path = settings.DOCS_DIR,
            metadata_file: Path = Path(f"{settings.METADATA_DIR}/ingestion_metadata.json"),
            chunk_size: int = 500, 
            chunk_overlap: int = 50,
            force_reingest: bool = False
        ):
        """
        Initialize ingestion system
        
        Args:
            temp_dir: Temp directory for downloads
            metadata_file: File for tracking documents
            chunk_size: Size of chunks for RAG
            chunk_overlap: Overlap between chunks
            force_reingest: If True, reprocess all documents ignoring metadata
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.docs_dir = docs_dir
        self.metadata_file = metadata_file
        self.force_reingest = force_reingest

        if force_reingest:
            logger.info("FORCE_REINGEST ativated")
            self.processed_docs = {}
        else:
            self.processed_docs = self._load_metadata()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len, 
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _load_metadata(self) -> Dict:
        """Load metadata"""
        if not self.metadata_file.exists():
            return {}
        
        try:
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content:
                    return {}
                return json.loads(content)
        except json.JSONDecodeError:
            logger.warning("Empty metadata, restarting...")
            return {}
    
    def _save_metadata(self):
        """Salve metadata"""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(
                self.processed_docs,
                indent=2, 
                fp=f, 
                ensure_ascii=False
            )
    
    def _generate_hash(self, content: str, file_id: str) -> str:
        """Generates unique hash to avoid duplicated"""
        unique_string = f"{file_id}_{content[:1000]}"
        return hashlib.sha256(unique_string.encode('utf-8')).hexdigest()
    
    def _is_duplicate(self, doc_hash: str) -> bool:
        """Verify duplicated"""
        if self.force_reingest:
            return False
        return doc_hash in self.processed_docs

    def ingest_from_local_directory(self, directory: Path | None = None, namespace: str = 'default') -> dict | list:
        """
        Ingest documents from local directory
        
        Args:
            directory: dir path
            namespace: namespace for organization
            
        Returns:
            Lista de documentos processados
        """
        stats = {
            'total_files': 0,
            'processed_files': 0,
            'duplicate_files': 0,
            'error_files': 0,
            'skipped': 0
        }

        if directory is None:
            logger.info("No directory specified!")
            directory = self.docs_dir

        logger.info(f"[DEBUG] Effective dict of inspection: {directory.resolve()}")
        logger.info(f"[DEBUG] Files found:")
        for p in directory.rglob('*'):
            logger.info(f"  - {p}")

        logger.info(f"Processing: {directory}")
        
        all_documents = []
        
        if not directory.exists():
            logger.error(f"Folder does not exist: {directory}")
            return []
        
        for file_path in directory.rglob('*'):
            if file_path.is_file():
                stats['total_files'] += 1
                try:
                    content = DocumentProcessor.process_file(file_path)
                    
                    if not content:
                        logger.info(f"Empty content, skipping: {file_path.name}")
                        stats['skipped'] += 1
                        continue
                    
                    logger.info(f"[DEBUG] Content extracted from {file_path.name}: {content[:40]}...")
                    doc_hash = self._generate_hash(content, str(file_path))
                    
                    if self._is_duplicate(doc_hash):
                        logger.info(f"✓ Duplicate document, skipping: {file_path.name}")
                        stats['duplicate_files'] += 1
                        continue
                    
                    metadata = DocumentMetadata(
                        doc_id=str(file_path),
                        title=file_path.name,
                        source=str(file_path),
                        file_type=file_path.suffix,
                        size_bytes=file_path.stat().st_size,
                        hash=doc_hash,
                        processed_at=datetime.now().isoformat()
                    )
                    
                    logger.info(f"[DEBUG] Metadata created for {file_path.name}: {asdict(metadata)}")
                    chunks = self.text_splitter.split_text(content)
                    
                    for i, chunk in enumerate(chunks):
                        doc = Document(
                            page_content=chunk,
                            metadata={
                                **asdict(metadata),
                                'chunk_index': i,
                                'total_chunks': len(chunks)
                            }
                        )
                        all_documents.append(doc)
                    
                    self.processed_docs[doc_hash] = asdict(metadata)
                    stats['processed_files'] += 1
                    logger.info(f"✓ Processado: {file_path.name} ({len(chunks)} chunks)")
                    
                except Exception as e:
                    logger.error(f"❌ Erro ao processar {file_path}: {e}")
                    stats['error_files'] += 1
        
        logger.info(f"\n Ingestion summary:")
        logger.info(f"   Total files: {stats['total_files']}")
        logger.info(f"   Processed: {stats['processed_files']}")
        logger.info(f"   Duplicated: {stats['duplicate_files']}")
        logger.info(f"   Error: {stats['error_files']}")
        logger.info(f"   Skipped: {stats['skipped']}")
        logger.info(f"   Total chunks: {len(all_documents)}")
        
        self._save_metadata()
        return all_documents