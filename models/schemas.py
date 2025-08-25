"""
Pydantic models for API request/response schemas.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class ProcessPDFRequest(BaseModel):
    """Request schema for PDF processing."""
    s3_bucket: str = Field(..., description="S3 bucket name containing the PDF")
    s3_key: str = Field(..., description="S3 key (path) to the PDF file")
    index_name: str = Field(..., description="Name of the vector database index")
    chunk_size: Optional[int] = Field(1000, description="Target size of each chunk in tokens")
    chunk_overlap: Optional[int] = Field(100, description="Number of tokens to overlap between chunks")
    metadata: Optional[Dict[str, Any]] = Field(default={}, description="Additional metadata to include with chunks")


class ProcessPDFResponse(BaseModel):
    """Response schema for PDF processing request."""
    job_id: str = Field(..., description="Unique identifier for the processing job")
    status: str = Field(..., description="Status of the processing job")
    message: str = Field(..., description="Human-readable message about the job")
    timestamp: datetime = Field(..., description="Timestamp when the response was generated")


class ChunkData(BaseModel):
    """Schema for a text chunk."""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    content: str = Field(..., description="Text content of the chunk")
    chunk_index: int = Field(..., description="Index of the chunk within the document")
    source_file: str = Field(..., description="Original PDF file name/path")
    blob_url: str = Field(..., description="S3 blob URL for the source PDF")
    token_count: int = Field(..., description="Number of tokens in the chunk")
    metadata: Dict[str, Any] = Field(default={}, description="Additional metadata for the chunk")


class ChunkResponse(BaseModel):
    """Response schema for a processed chunk."""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    vector_id: str = Field(..., description="Vector database ID for the stored embedding")
    source_file: str = Field(..., description="Original PDF file name/path")
    blob_url: str = Field(..., description="S3 blob URL for the source PDF")
    chunk_index: int = Field(..., description="Index of the chunk within the document")
    token_count: int = Field(..., description="Number of tokens in the chunk")
    status: str = Field(..., description="Processing status of the chunk")


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str = Field(..., description="Health status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="Service version")
    timestamp: datetime = Field(..., description="Timestamp of the health check")


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    timestamp: datetime = Field(..., description="Timestamp when the error occurred")
    job_id: Optional[str] = Field(None, description="Job ID if applicable")