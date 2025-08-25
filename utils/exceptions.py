"""
Custom exceptions for the PDF chunking microservice.
"""

from typing import Optional, Dict, Any


class PDFChunkerException(Exception):
    """Base exception for PDF chunker microservice."""
    
    def __init__(self, 
                 message: str, 
                 error_code: Optional[str] = None,
                 details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(self.message)


class S3ServiceException(PDFChunkerException):
    """Exception raised by S3 service operations."""
    pass


class PDFProcessingException(PDFChunkerException):
    """Exception raised during PDF processing."""
    pass


class VectorServiceException(PDFChunkerException):
    """Exception raised by vector service operations."""
    pass


class ConfigurationException(PDFChunkerException):
    """Exception raised for configuration issues."""
    pass


class ValidationException(PDFChunkerException):
    """Exception raised for input validation errors."""
    pass


class ExternalServiceException(PDFChunkerException):
    """Exception raised when external services are unavailable."""
    pass