"""
Configuration management for the PDF chunking microservice.
"""

import os
from typing import Optional
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    embedding_model: str = Field("text-embedding-3-large", env="EMBEDDING_MODEL")
    embedding_dimension: int = Field(3072, env="EMBEDDING_DIMENSION")
    
    # Pinecone Configuration
    pinecone_api_key: str = Field(..., env="PINECONE_API_KEY")
    pinecone_index_name: Optional[str] = Field(None, env="PINECONE_INDEX_NAME")
    
    # AWS S3 Configuration
    aws_access_key_id: str = Field(..., env="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(..., env="AWS_SECRET_ACCESS_KEY")
    aws_region: str = Field("us-east-1", env="AWS_REGION")
    default_s3_bucket: Optional[str] = Field(None, env="DEFAULT_S3_BUCKET")
    
    # PDF Processing Configuration
    default_chunk_size: int = Field(1000, env="DEFAULT_CHUNK_SIZE")
    default_chunk_overlap: int = Field(100, env="DEFAULT_CHUNK_OVERLAP")
    max_content_length: int = Field(35000, env="MAX_CONTENT_LENGTH")
    max_tokens_per_batch: int = Field(180000, env="MAX_TOKENS_PER_BATCH")
    pinecone_batch_size: int = Field(50, env="PINECONE_BATCH_SIZE")
    
    # Microservice Configuration
    log_level: str = Field("INFO", env="LOG_LEVEL")
    max_workers: int = Field(4, env="MAX_WORKERS")
    host: str = Field("0.0.0.0", env="HOST")
    port: int = Field(8000, env="PORT")
    
    # Security Configuration
    secret_key: Optional[str] = Field(None, env="SECRET_KEY")
    cors_origins: str = Field("*", env="CORS_ORIGINS")
    
    # Health Check Configuration
    health_check_timeout: int = Field(30, env="HEALTH_CHECK_TIMEOUT")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()