"""
PDF Chunking Microservice

A FastAPI microservice that downloads PDFs from S3, chunks them into smaller pieces,
generates embeddings, and stores them in a vector database with proper metadata
including source blob URLs.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from typing import List, Optional, Dict, Any
import traceback
from datetime import datetime
import uuid

from config import settings
from utils.logging_config import get_logger
from utils.exceptions import (
    PDFChunkerException,
    S3ServiceException,
    PDFProcessingException,
    VectorServiceException,
    ValidationException,
    ExternalServiceException
)
from services.pdf_processor import PDFProcessor
from services.s3_service import S3Service
from services.vector_service import VectorService
from models.schemas import (
    ProcessPDFRequest,
    ProcessPDFResponse,
    ChunkResponse,
    HealthResponse,
    ErrorResponse
)

# Configure logging
logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="PDF Chunking Microservice",
    description="A microservice for processing PDFs from S3 into vector embeddings",
    version="1.0.0"
)

# Add CORS middleware
cors_origins = settings.cors_origins.split(",") if settings.cors_origins != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(PDFChunkerException)
async def pdf_chunker_exception_handler(request: Request, exc: PDFChunkerException):
    """Handle custom PDF chunker exceptions."""
    logger.error(f"PDFChunkerException: {exc.message} - Details: {exc.details}")
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error=exc.error_code or "PDF_CHUNKER_ERROR",
            message=exc.message,
            timestamp=datetime.now()
        ).dict()
    )


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    """Handle Pydantic validation errors."""
    logger.error(f"Validation error: {exc}")
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="VALIDATION_ERROR",
            message="Invalid request data",
            timestamp=datetime.now()
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unexpected error: {exc}\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="INTERNAL_SERVER_ERROR",
            message="An unexpected error occurred",
            timestamp=datetime.now()
        ).dict()
    )


# Initialize services
try:
    pdf_processor = PDFProcessor(
        embedding_model=settings.embedding_model,
        default_chunk_size=settings.default_chunk_size,
        default_chunk_overlap=settings.default_chunk_overlap,
        max_content_length=settings.max_content_length
    )
    s3_service = S3Service()
    vector_service = VectorService(
        embedding_model=settings.embedding_model,
        embedding_dimension=settings.embedding_dimension,
        batch_size=settings.pinecone_batch_size
    )
    logger.info("Services initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize services: {e}")
    raise


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with basic service information."""
    return HealthResponse(
        status="healthy",
        service="pdf-chunking-microservice",
        version="1.0.0",
        timestamp=datetime.now()
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Test connections to external services
        s3_healthy = await s3_service.health_check()
        vector_healthy = await vector_service.health_check()
        
        if s3_healthy and vector_healthy:
            return HealthResponse(
                status="healthy",
                service="pdf-chunking-microservice",
                version="1.0.0",
                timestamp=datetime.now()
            )
        else:
            raise HTTPException(status_code=503, detail="External service connectivity issues")
            
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")


@app.post("/process-pdf", response_model=ProcessPDFResponse)
async def process_pdf(request: ProcessPDFRequest, background_tasks: BackgroundTasks):
    """
    Process a PDF from S3: download, chunk, embed, and store in vector database.
    
    Args:
        request: Contains S3 bucket, key, and processing options
        background_tasks: FastAPI background tasks for async processing
    
    Returns:
        ProcessPDFResponse with job ID and status
    """
    job_id = str(uuid.uuid4())
    logger.info(f"Starting PDF processing job {job_id} for {request.s3_bucket}/{request.s3_key}")
    
    # Validate inputs
    if not request.s3_bucket or not request.s3_key:
        raise ValidationException("S3 bucket and key are required")
    
    if not request.index_name:
        raise ValidationException("Pinecone index name is required")
    
    # Validate file exists before starting background task
    try:
        file_exists = await s3_service.file_exists(request.s3_bucket, request.s3_key)
        if not file_exists:
            raise S3ServiceException(
                f"File not found: {request.s3_bucket}/{request.s3_key}",
                error_code="FILE_NOT_FOUND"
            )
    except S3ServiceException:
        raise
    except Exception as e:
        raise S3ServiceException(
            f"Error checking file existence: {str(e)}",
            error_code="S3_ACCESS_ERROR"
        )
    
    # Add background task for processing
    background_tasks.add_task(
        process_pdf_background,
        job_id,
        request.s3_bucket,
        request.s3_key,
        request.index_name,
        request.chunk_size,
        request.chunk_overlap,
        request.metadata
    )
    
    return ProcessPDFResponse(
        job_id=job_id,
        status="processing",
        message=f"PDF processing started for {request.s3_key}",
        timestamp=datetime.now()
    )


@app.get("/job/{job_id}/status")
async def get_job_status(job_id: str):
    """Get the status of a processing job."""
    # TODO: Implement job status tracking with Redis or database
    return {"job_id": job_id, "status": "not_implemented", "message": "Job status tracking not yet implemented"}


@app.post("/process-pdf-sync", response_model=List[ChunkResponse])
async def process_pdf_sync(request: ProcessPDFRequest):
    """
    Synchronously process a PDF from S3 and return chunks immediately.
    Use this for smaller PDFs where immediate response is needed.
    """
    logger.info(f"Starting synchronous PDF processing for {request.s3_bucket}/{request.s3_key}")
    
    # Validate inputs
    if not request.s3_bucket or not request.s3_key:
        raise ValidationException("S3 bucket and key are required")
    
    if not request.index_name:
        raise ValidationException("Pinecone index name is required")
    
    try:
        # Download PDF from S3
        pdf_content = await s3_service.download_file(request.s3_bucket, request.s3_key)
        
        # Generate blob URL for metadata
        blob_url = s3_service.generate_blob_url(request.s3_bucket, request.s3_key)
        
        # Process PDF into chunks
        chunks = await pdf_processor.process_pdf(
            pdf_content,
            request.s3_key,
            blob_url,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            additional_metadata=request.metadata
        )
        
        if not chunks:
            raise PDFProcessingException(
                f"No chunks were generated from PDF: {request.s3_key}",
                error_code="NO_CHUNKS_GENERATED"
            )
        
        # Generate embeddings and store in vector database
        chunk_responses = await vector_service.store_chunks(
            chunks,
            request.index_name
        )
        
        logger.info(f"Successfully processed {len(chunk_responses)} chunks for {request.s3_key}")
        return chunk_responses
        
    except (S3ServiceException, PDFProcessingException, VectorServiceException):
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing PDF synchronously: {e}")
        raise PDFChunkerException(
            f"Failed to process PDF: {str(e)}",
            error_code="PROCESSING_ERROR"
        )


async def process_pdf_background(
    job_id: str,
    s3_bucket: str,
    s3_key: str,
    index_name: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None
):
    """Background task for processing PDFs."""
    logger.info(f"Background processing started for job {job_id}")
    
    try:
        # Download PDF from S3
        pdf_content = await s3_service.download_file(s3_bucket, s3_key)
        logger.debug(f"Downloaded PDF content for job {job_id}: {len(pdf_content)} bytes")
        
        # Generate blob URL for metadata
        blob_url = s3_service.generate_blob_url(s3_bucket, s3_key)
        
        # Process PDF into chunks
        chunks = await pdf_processor.process_pdf(
            pdf_content,
            s3_key,
            blob_url,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            additional_metadata=metadata
        )
        
        if not chunks:
            logger.warning(f"No chunks generated for job {job_id}")
            # TODO: Store warning status in database/cache
            return
        
        logger.info(f"Generated {len(chunks)} chunks for job {job_id}")
        
        # Generate embeddings and store in vector database
        chunk_responses = await vector_service.store_chunks(chunks, index_name)
        
        # Count successful chunks
        successful_chunks = len([r for r in chunk_responses if r.status == "completed"])
        failed_chunks = len([r for r in chunk_responses if r.status == "failed"])
        
        if failed_chunks > 0:
            logger.warning(f"Job {job_id} completed with {failed_chunks} failed chunks out of {len(chunk_responses)}")
        else:
            logger.info(f"Background job {job_id} completed successfully with {successful_chunks} chunks")
        
        # TODO: Store job result in database/cache for status retrieval
        
    except S3ServiceException as e:
        logger.error(f"S3 error in background job {job_id}: {e.message}")
        # TODO: Store S3 error status in database/cache
        
    except PDFProcessingException as e:
        logger.error(f"PDF processing error in background job {job_id}: {e.message}")
        # TODO: Store processing error status in database/cache
        
    except VectorServiceException as e:
        logger.error(f"Vector service error in background job {job_id}: {e.message}")
        # TODO: Store vector error status in database/cache
        
    except Exception as e:
        logger.error(f"Unexpected error in background job {job_id}: {e}")
        # TODO: Store general error status in database/cache


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)