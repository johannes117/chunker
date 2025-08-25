"""
Vector Service

Handles embedding generation and vector database operations.
"""

import logging
import os
from typing import List, Dict, Any
from openai import OpenAI
from pinecone import Pinecone
import tiktoken
import uuid
from models.schemas import ChunkData, ChunkResponse
from utils.logging_config import get_logger
from utils.exceptions import VectorServiceException

logger = get_logger(__name__)


class VectorService:
    """Service for handling vector operations with OpenAI embeddings and Pinecone."""
    
    def __init__(self,
                 embedding_model: str = "text-embedding-3-large",
                 embedding_dimension: int = 3072,
                 batch_size: int = 50):
        """
        Initialize vector service.
        
        Args:
            embedding_model: OpenAI embedding model name
            embedding_dimension: Embedding vector dimension
            batch_size: Batch size for Pinecone upserts
        """
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self.batch_size = batch_size
        
        # Initialize OpenAI client
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise VectorServiceException(
                "OPENAI_API_KEY environment variable is required",
                error_code="MISSING_OPENAI_KEY"
            )
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        # Initialize Pinecone client
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        if not pinecone_api_key:
            raise VectorServiceException(
                "PINECONE_API_KEY environment variable is required",
                error_code="MISSING_PINECONE_KEY"
            )
        self.pinecone_client = Pinecone(api_key=pinecone_api_key)
        
        # Initialize tokenizer
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Embedding configuration
        self.max_tokens_per_batch = 180000  # Conservative limit for OpenAI API
    
    async def store_chunks(self, chunks: List[ChunkData], index_name: str) -> List[ChunkResponse]:
        """
        Generate embeddings for chunks and store them in Pinecone.
        
        Args:
            chunks: List of ChunkData objects to process
            index_name: Name of the Pinecone index
            
        Returns:
            List of ChunkResponse objects with processing results
        """
        try:
            logger.info(f"Processing {len(chunks)} chunks for index '{index_name}'")
            
            # Validate index exists and has correct dimension
            await self._validate_index(index_name)
            
            # Generate embeddings
            embeddings = await self._generate_embeddings([chunk.content for chunk in chunks])
            
            if len(embeddings) != len(chunks):
                raise Exception(f"Embedding count mismatch: {len(embeddings)} embeddings for {len(chunks)} chunks")
            
            # Prepare vectors for Pinecone
            vectors_to_upsert = []
            chunk_responses = []
            
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                vector_id = str(uuid.uuid4())
                
                # Prepare metadata for Pinecone
                metadata = {
                    'content': chunk.content,
                    'source_file': chunk.source_file,
                    'blob_url': chunk.blob_url,
                    'chunk_index': chunk.chunk_index,
                    'token_count': chunk.token_count,
                    'chunk_id': chunk.chunk_id
                }
                
                # Add any additional metadata
                if chunk.metadata:
                    metadata.update(chunk.metadata)
                
                # Prepare vector for upsert
                vectors_to_upsert.append({
                    "id": vector_id,
                    "values": embedding,
                    "metadata": metadata
                })
                
                # Prepare response
                chunk_response = ChunkResponse(
                    chunk_id=chunk.chunk_id,
                    vector_id=vector_id,
                    source_file=chunk.source_file,
                    blob_url=chunk.blob_url,
                    chunk_index=chunk.chunk_index,
                    token_count=chunk.token_count,
                    status="pending"
                )
                chunk_responses.append(chunk_response)
            
            # Upsert to Pinecone in batches
            index = self.pinecone_client.Index(index_name)
            await self._upsert_vectors(index, vectors_to_upsert, chunk_responses)
            
            logger.info(f"Successfully stored {len(chunk_responses)} chunks in index '{index_name}'")
            return chunk_responses
            
        except VectorServiceException:
            raise
        except Exception as e:
            logger.error(f"Error storing chunks in vector database: {e}")
            raise VectorServiceException(
                f"Failed to store chunks: {str(e)}",
                error_code="STORAGE_ERROR"
            )
    
    async def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenAI API.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            # Clean texts
            texts = [t.replace("\n", " ") for t in texts]
            all_embeddings = []
            
            # Process in batches to stay under token limits
            current_batch = []
            current_token_count = 0
            batch_count = 0
            
            for i, text in enumerate(texts):
                text_tokens = len(self.tokenizer.encode(text))
                
                # If adding this text would exceed the limit, process current batch
                if current_token_count + text_tokens > self.max_tokens_per_batch and current_batch:
                    batch_count += 1
                    embeddings = await self._process_embedding_batch(current_batch, batch_count)
                    all_embeddings.extend(embeddings)
                    
                    # Start new batch
                    current_batch = [text]
                    current_token_count = text_tokens
                else:
                    current_batch.append(text)
                    current_token_count += text_tokens
            
            # Process the final batch
            if current_batch:
                batch_count += 1
                embeddings = await self._process_embedding_batch(current_batch, batch_count)
                all_embeddings.extend(embeddings)
            
            logger.info(f"Generated {len(all_embeddings)} embeddings in {batch_count} batches")
            return all_embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise VectorServiceException(
                f"Failed to generate embeddings: {str(e)}",
                error_code="EMBEDDING_ERROR"
            )
    
    async def _process_embedding_batch(self, texts: List[str], batch_num: int) -> List[List[float]]:
        """
        Process a single batch of texts for embedding generation.
        
        Args:
            texts: List of texts to embed
            batch_num: Batch number for logging
            
        Returns:
            List of embeddings
        """
        try:
            actual_tokens = sum(len(self.tokenizer.encode(t)) for t in texts)
            logger.debug(f"Processing embedding batch {batch_num} with {len(texts)} texts ({actual_tokens:,} tokens)")
            
            if actual_tokens > 300000:  # Safety check
                raise VectorServiceException(
                    f"Batch {batch_num} too large: {actual_tokens:,} tokens exceed 300k limit",
                    error_code="BATCH_TOO_LARGE"
                )
            
            response = self.openai_client.embeddings.create(
                input=texts,
                model=self.embedding_model
            )
            
            embeddings = [item.embedding for item in response.data]
            logger.debug(f"Successfully generated {len(embeddings)} embeddings for batch {batch_num}")
            return embeddings
            
        except VectorServiceException:
            raise
        except Exception as e:
            logger.error(f"Error processing embedding batch {batch_num}: {e}")
            raise VectorServiceException(
                f"Failed to process embedding batch: {str(e)}",
                error_code="BATCH_PROCESSING_ERROR"
            )
    
    async def _upsert_vectors(self, 
                            index, 
                            vectors: List[Dict[str, Any]], 
                            chunk_responses: List[ChunkResponse]):
        """
        Upsert vectors to Pinecone index in batches.
        
        Args:
            index: Pinecone index object
            vectors: List of vectors to upsert
            chunk_responses: List of chunk responses to update with status
        """
        try:
            logger.info(f"Upserting {len(vectors)} vectors in batches of {self.batch_size}")
            
            for i in range(0, len(vectors), self.batch_size):
                batch = vectors[i:i + self.batch_size]
                batch_responses = chunk_responses[i:i + self.batch_size]
                
                try:
                    # Upsert batch to Pinecone
                    index.upsert(vectors=batch)
                    
                    # Update response status
                    for response in batch_responses:
                        response.status = "completed"
                    
                    batch_num = i // self.batch_size + 1
                    total_batches = (len(vectors) - 1) // self.batch_size + 1
                    logger.debug(f"Successfully upserted batch {batch_num}/{total_batches}")
                    
                except Exception as e:
                    logger.error(f"Error upserting batch {i//self.batch_size + 1}: {e}")
                    
                    # Update response status to failed
                    for response in batch_responses:
                        response.status = "failed"
                    
                    raise Exception(f"Failed to upsert batch: {str(e)}")
            
            logger.info(f"Successfully upserted all {len(vectors)} vectors")
            
        except Exception as e:
            logger.error(f"Error during vector upsert: {e}")
            raise
    
    async def _validate_index(self, index_name: str):
        """
        Validate that the Pinecone index exists and has the correct dimension.
        
        Args:
            index_name: Name of the index to validate
            
        Raises:
            Exception: If index doesn't exist or has wrong dimension
        """
        try:
            index_description = self.pinecone_client.describe_index(index_name)
            
            if index_description.dimension != self.embedding_dimension:
                raise Exception(
                    f"Index '{index_name}' has dimension {index_description.dimension}, "
                    f"but model '{self.embedding_model}' requires {self.embedding_dimension}"
                )
            
            logger.debug(f"Index '{index_name}' validation passed")
            
        except Exception as e:
            if "not found" in str(e).lower():
                raise Exception(f"Index '{index_name}' not found. Please create the index first.")
            else:
                raise Exception(f"Error validating index '{index_name}': {str(e)}")
    
    async def health_check(self) -> bool:
        """
        Check if vector services (OpenAI and Pinecone) are accessible.
        
        Returns:
            True if services are accessible, False otherwise
        """
        try:
            # Test OpenAI connection
            self.openai_client.models.list()
            
            # Test Pinecone connection
            self.pinecone_client.list_indexes()
            
            logger.debug("Vector service health check passed")
            return True
            
        except Exception as e:
            logger.error(f"Vector service health check failed: {e}")
            return False