"""
PDF Processing Service

Handles PDF text extraction, chunking, and preparation for embedding.
"""

import logging
import tiktoken
import pypdf
import uuid
from typing import List, Optional, Dict, Any
from io import BytesIO
from models.schemas import ChunkData
from utils.logging_config import get_logger
from utils.exceptions import PDFProcessingException

logger = get_logger(__name__)


class PDFProcessor:
    """Service for processing PDF documents into text chunks."""
    
    def __init__(self, 
                 embedding_model: str = "text-embedding-3-large",
                 default_chunk_size: int = 1000,
                 default_chunk_overlap: int = 100,
                 max_content_length: int = 35000):
        """
        Initialize PDF processor.
        
        Args:
            embedding_model: OpenAI embedding model name
            default_chunk_size: Default chunk size in tokens
            default_chunk_overlap: Default overlap between chunks in tokens
            max_content_length: Maximum content length for metadata
        """
        self.embedding_model = embedding_model
        self.default_chunk_size = default_chunk_size
        self.default_chunk_overlap = default_chunk_overlap
        self.max_content_length = max_content_length
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Embedding model configuration
        self.embedding_ctx_length = 8191  # Max tokens for text-embedding-3-large
        
    async def process_pdf(self,
                         pdf_content: bytes,
                         source_filename: str,
                         blob_url: str,
                         chunk_size: Optional[int] = None,
                         chunk_overlap: Optional[int] = None,
                         additional_metadata: Optional[Dict[str, Any]] = None) -> List[ChunkData]:
        """
        Process PDF content into text chunks with metadata.
        
        Args:
            pdf_content: PDF file content as bytes
            source_filename: Original filename/path of the PDF
            blob_url: S3 blob URL for the source PDF
            chunk_size: Size of each chunk in tokens (optional)
            chunk_overlap: Overlap between chunks in tokens (optional)
            additional_metadata: Additional metadata to include with chunks
            
        Returns:
            List of ChunkData objects
        """
        try:
            logger.info(f"Processing PDF: {source_filename}")
            
            # Extract text from PDF
            document_text = await self._extract_pdf_text(pdf_content, source_filename)
            if not document_text:
                logger.warning(f"No text extracted from PDF: {source_filename}")
                return []
            
            # Use provided parameters or defaults
            chunk_size = chunk_size or self.default_chunk_size
            chunk_overlap = chunk_overlap or self.default_chunk_overlap
            
            # Chunk the text
            text_chunks = self._chunk_text_with_tokens(document_text, chunk_size, chunk_overlap)
            if not text_chunks:
                logger.warning(f"No chunks created from PDF: {source_filename}")
                return []
            
            # Create ChunkData objects
            chunk_data_list = []
            for i, chunk_text in enumerate(text_chunks):
                chunk_id = str(uuid.uuid4())
                token_count = len(self.tokenizer.encode(chunk_text))
                
                # Prepare metadata
                metadata = {
                    'source_file': source_filename,
                    'blob_url': blob_url,
                    'chunk_index': i,
                    'token_count': token_count,
                    'original_length': len(chunk_text),
                    'processing_model': self.embedding_model
                }
                
                # Add additional metadata if provided
                if additional_metadata:
                    metadata.update(additional_metadata)
                
                # Truncate content if too long for metadata storage
                content = chunk_text
                if len(content) > self.max_content_length:
                    content = content[:self.max_content_length] + "..."
                    logger.debug(f"Truncated chunk {i} content for metadata storage")
                
                chunk_data = ChunkData(
                    chunk_id=chunk_id,
                    content=content,
                    chunk_index=i,
                    source_file=source_filename,
                    blob_url=blob_url,
                    token_count=token_count,
                    metadata=metadata
                )
                
                chunk_data_list.append(chunk_data)
            
            logger.info(f"Successfully processed {len(chunk_data_list)} chunks from {source_filename}")
            return chunk_data_list
            
        except Exception as e:
            logger.error(f"Error processing PDF {source_filename}: {e}")
            raise PDFProcessingException(
                f"Failed to process PDF: {str(e)}",
                error_code="PROCESSING_ERROR",
                details={"filename": source_filename}
            )
    
    async def _extract_pdf_text(self, pdf_content: bytes, filename: str) -> str:
        """
        Extract text from PDF content.
        
        Args:
            pdf_content: PDF file content as bytes
            filename: Filename for logging purposes
            
        Returns:
            Extracted text string
        """
        try:
            pdf_stream = BytesIO(pdf_content)
            reader = pypdf.PdfReader(pdf_stream)
            
            text_parts = []
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    logger.warning(f"Error extracting text from page {page_num + 1} of {filename}: {e}")
                    continue
            
            if not text_parts:
                logger.warning(f"No text found in PDF: {filename}")
                return ""
            
            # Join all pages and clean up text
            full_text = "".join(text_parts)
            cleaned_text = full_text.replace("\t", " ").replace("  ", " ")
            
            logger.debug(f"Extracted {len(cleaned_text)} characters from {filename}")
            return cleaned_text
            
        except Exception as e:
            logger.error(f"Error reading PDF {filename}: {e}")
            return ""
    
    def _chunk_text_with_tokens(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Chunk text into smaller pieces based on token count, respecting sentence boundaries.
        
        Args:
            text: Input text to chunk
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of tokens to overlap between chunks
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        # Split the text into sentences
        sentences = text.split('. ')
        chunks = []
        current_chunk = ""
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(self.tokenizer.encode(sentence))
            
            if current_length + sentence_length <= chunk_size:
                current_chunk += sentence + '. '
                current_length += sentence_length
            else:
                # If a single sentence is too long, we must split it
                if sentence_length > chunk_size:
                    # Force split the long sentence
                    sub_sentences = [sentence[i:i+chunk_size] for i in range(0, len(sentence), chunk_size)]
                    chunks.extend(sub_sentences)
                else:
                    # Add the completed chunk and start a new one
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    
                    # Create overlap with previous chunk
                    if chunks and chunk_overlap > 0:
                        prev_chunk_sentences = current_chunk.split('. ')
                        overlap_sentences = prev_chunk_sentences[-min(5, len(prev_chunk_sentences)):]
                        overlap_text = '. '.join(overlap_sentences)
                        
                        # Ensure overlap doesn't exceed chunk_overlap tokens
                        overlap_tokens = len(self.tokenizer.encode(overlap_text))
                        if overlap_tokens > chunk_overlap:
                            # Truncate overlap to fit within chunk_overlap
                            overlap_encoded = self.tokenizer.encode(overlap_text)[:chunk_overlap]
                            overlap_text = self.tokenizer.decode(overlap_encoded)
                        
                        current_chunk = overlap_text + '. ' + sentence + '. '
                    else:
                        current_chunk = sentence + '. '
                    
                    current_length = len(self.tokenizer.encode(current_chunk))
        
        # Add the final chunk if it exists
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # Final check to ensure no chunk exceeds the model's absolute max length
        final_chunks = []
        for chunk in chunks:
            if len(self.tokenizer.encode(chunk)) > self.embedding_ctx_length:
                # If a chunk is still too long, truncate it. This is a fallback.
                truncated_tokens = self.tokenizer.encode(chunk)[:self.embedding_ctx_length]
                final_chunks.append(self.tokenizer.decode(truncated_tokens))
                logger.warning(f"Truncated chunk to {self.embedding_ctx_length} tokens")
            else:
                final_chunks.append(chunk)
        
        logger.debug(f"Created {len(final_chunks)} chunks from text")
        return final_chunks
    
    def get_token_count(self, text: str) -> int:
        """
        Get the token count for a given text.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        return len(self.tokenizer.encode(text))