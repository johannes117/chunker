"""
S3 Service for downloading PDFs and generating blob URLs.
"""

import boto3
import logging
from typing import Optional
from botocore.exceptions import NoCredentialsError, ClientError
import os
from urllib.parse import quote
from utils.logging_config import get_logger
from utils.exceptions import S3ServiceException

logger = get_logger(__name__)


class S3Service:
    """Service for handling S3 operations."""
    
    def __init__(self):
        """Initialize S3 client with AWS credentials."""
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
            aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        self.default_bucket = os.getenv('DEFAULT_S3_BUCKET')
    
    async def download_file(self, bucket: str, key: str) -> bytes:
        """
        Download a file from S3 and return its content as bytes.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            
        Returns:
            File content as bytes
            
        Raises:
            Exception: If file cannot be downloaded
        """
        try:
            logger.info(f"Downloading {bucket}/{key} from S3")
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            content = response['Body'].read()
            logger.info(f"Successfully downloaded {len(content)} bytes from {bucket}/{key}")
            return content
            
        except NoCredentialsError:
            logger.error("AWS credentials not found")
            raise S3ServiceException(
                "AWS credentials not configured",
                error_code="CREDENTIALS_NOT_FOUND"
            )
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'NoSuchKey':
                logger.error(f"File {bucket}/{key} not found in S3")
                raise S3ServiceException(
                    f"File not found: {bucket}/{key}",
                    error_code="FILE_NOT_FOUND"
                )
            elif error_code == 'NoSuchBucket':
                logger.error(f"Bucket {bucket} not found")
                raise S3ServiceException(
                    f"Bucket not found: {bucket}",
                    error_code="BUCKET_NOT_FOUND"
                )
            else:
                logger.error(f"Error downloading file from S3: {e}")
                raise S3ServiceException(
                    f"S3 download error: {str(e)}",
                    error_code="DOWNLOAD_ERROR"
                )
                
        except Exception as e:
            logger.error(f"Unexpected error downloading file from S3: {e}")
            raise S3ServiceException(
                f"Failed to download file: {str(e)}",
                error_code="UNEXPECTED_ERROR"
            )
    
    def generate_blob_url(self, bucket: str, key: str, expiration: int = 3600) -> str:
        """
        Generate a presigned URL for the S3 object.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            expiration: URL expiration time in seconds (default: 1 hour)
            
        Returns:
            Presigned URL string
        """
        try:
            url = self.s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': bucket, 'Key': key},
                ExpiresIn=expiration
            )
            logger.debug(f"Generated presigned URL for {bucket}/{key}")
            return url
            
        except Exception as e:
            logger.error(f"Error generating presigned URL for {bucket}/{key}: {e}")
            # Fallback to public URL if presigned URL fails
            return f"https://{bucket}.s3.amazonaws.com/{quote(key)}"
    
    def generate_permanent_url(self, bucket: str, key: str) -> str:
        """
        Generate a permanent S3 URL (assumes public read access).
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            
        Returns:
            Permanent S3 URL string
        """
        return f"https://{bucket}.s3.amazonaws.com/{quote(key)}"
    
    async def health_check(self) -> bool:
        """
        Check if S3 service is accessible.
        
        Returns:
            True if S3 is accessible, False otherwise
        """
        try:
            # Try to list buckets to test connectivity
            self.s3_client.list_buckets()
            logger.debug("S3 health check passed")
            return True
            
        except Exception as e:
            logger.error(f"S3 health check failed: {e}")
            return False
    
    async def file_exists(self, bucket: str, key: str) -> bool:
        """
        Check if a file exists in S3.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            
        Returns:
            True if file exists, False otherwise
        """
        try:
            self.s3_client.head_object(Bucket=bucket, Key=key)
            return True
            
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                return False
            else:
                logger.error(f"Error checking file existence: {e}")
                raise S3ServiceException(
                    f"Error checking file existence: {str(e)}",
                    error_code="FILE_CHECK_ERROR"
                )
                
        except Exception as e:
            logger.error(f"Unexpected error checking file existence: {e}")
            raise S3ServiceException(
                f"Failed to check file existence: {str(e)}",
                error_code="UNEXPECTED_ERROR"
            )
    
    async def get_file_metadata(self, bucket: str, key: str) -> dict:
        """
        Get metadata for an S3 object.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            
        Returns:
            Dictionary containing file metadata
        """
        try:
            response = self.s3_client.head_object(Bucket=bucket, Key=key)
            metadata = {
                'size': response.get('ContentLength', 0),
                'last_modified': response.get('LastModified'),
                'content_type': response.get('ContentType'),
                'etag': response.get('ETag', '').strip('"'),
                'metadata': response.get('Metadata', {})
            }
            return metadata
            
        except Exception as e:
            logger.error(f"Error getting file metadata for {bucket}/{key}: {e}")
            raise S3ServiceException(
                f"Failed to get file metadata: {str(e)}",
                error_code="METADATA_ERROR"
            )