# PDF Chunking Microservice

A production-ready FastAPI microservice that downloads PDFs from S3, processes them into semantic chunks, generates embeddings using OpenAI, and stores them in Pinecone vector database with comprehensive metadata including S3 blob URLs.

## 🚀 Features

### Core Functionality
- **S3 Integration**: Downloads PDFs directly from S3 buckets with configurable credentials
- **Semantic Chunking**: Intelligent text chunking that respects sentence boundaries
- **Vector Embeddings**: Uses OpenAI's `text-embedding-3-large` model for high-quality embeddings
- **Metadata Rich**: Each chunk includes source file references, S3 blob URLs, and custom metadata
- **Pinecone Storage**: Optimized batch upserts to Pinecone vector database

### Microservice Features
- **RESTful API**: Clean REST endpoints for synchronous and asynchronous processing
- **Background Processing**: Non-blocking PDF processing with job tracking
- **Health Checks**: Comprehensive health monitoring for all external dependencies
- **Error Handling**: Structured error responses with detailed logging
- **Docker Ready**: Complete containerization with production-ready configuration
- **Configuration Management**: Environment-based configuration with validation

### Production Ready
- **Logging**: Structured logging with configurable levels
- **Error Recovery**: Graceful handling of failures with detailed error responses
- **Resource Management**: Optimized batching for large documents
- **Security**: CORS configuration and secure environment variable handling
- **Monitoring**: Health check endpoints for load balancer integration

## 📋 API Endpoints

### Core Processing Endpoints

#### `POST /process-pdf-sync`
Synchronously process a PDF and return chunks immediately. Best for smaller PDFs.

**Request Body:**
```json
{
  "s3_bucket": "my-pdf-bucket",
  "s3_key": "documents/example.pdf",
  "index_name": "my-vector-index",
  "chunk_size": 1000,
  "chunk_overlap": 100,
  "metadata": {
    "document_type": "legal",
    "client_id": "client-123"
  }
}
```

**Response:**
```json
[
  {
    "chunk_id": "uuid-chunk-1",
    "vector_id": "uuid-vector-1",
    "source_file": "documents/example.pdf",
    "blob_url": "https://my-pdf-bucket.s3.amazonaws.com/documents/example.pdf",
    "chunk_index": 0,
    "token_count": 892,
    "status": "completed"
  }
]
```

#### `POST /process-pdf`
Start asynchronous PDF processing and return immediately with job ID.

**Request Body:** Same as synchronous endpoint

**Response:**
```json
{
  "job_id": "uuid-job-123",
  "status": "processing",
  "message": "PDF processing started for documents/example.pdf",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

#### `GET /job/{job_id}/status`
Get the status of an asynchronous processing job.

**Response:**
```json
{
  "job_id": "uuid-job-123",
  "status": "completed",
  "chunks_processed": 25,
  "message": "Processing completed successfully"
}
```

### Monitoring Endpoints

#### `GET /health`
Comprehensive health check including external service connectivity.

#### `GET /`
Basic service information and status.

## 🐳 Deployment

### Docker Deployment

1. **Build the image:**
```bash
docker build -t pdf-chunker:latest .
```

2. **Run with environment variables:**
```bash
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your-key \
  -e PINECONE_API_KEY=your-key \
  -e AWS_ACCESS_KEY_ID=your-key \
  -e AWS_SECRET_ACCESS_KEY=your-secret \
  pdf-chunker:latest
```

### Docker Compose Deployment

1. **Copy environment file:**
```bash
cp .env.microservice.example .env
```

2. **Edit `.env` with your credentials:**
```bash
# Required API keys and AWS credentials
OPENAI_API_KEY=sk-your-openai-key
PINECONE_API_KEY=your-pinecone-key
AWS_ACCESS_KEY_ID=your-aws-access-key
AWS_SECRET_ACCESS_KEY=your-aws-secret-key
```

3. **Deploy:**
```bash
docker-compose up -d
```

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdf-chunker
spec:
  replicas: 3
  selector:
    matchLabels:
      app: pdf-chunker
  template:
    metadata:
      labels:
        app: pdf-chunker
    spec:
      containers:
      - name: pdf-chunker
        image: pdf-chunker:latest
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: openai-key
        - name: PINECONE_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: pinecone-key
        - name: AWS_ACCESS_KEY_ID
          valueFrom:
            secretKeyRef:
              name: aws-secrets
              key: access-key-id
        - name: AWS_SECRET_ACCESS_KEY
          valueFrom:
            secretKeyRef:
              name: aws-secrets
              key: secret-access-key
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
```

## ⚙️ Configuration

### Required Environment Variables

```bash
# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key

# Pinecone Configuration  
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=your-default-index  # Optional default

# AWS S3 Configuration
AWS_ACCESS_KEY_ID=your-aws-access-key
AWS_SECRET_ACCESS_KEY=your-aws-secret-key
AWS_REGION=us-east-1  # Optional, defaults to us-east-1
DEFAULT_S3_BUCKET=your-bucket  # Optional default bucket
```

### Optional Configuration

```bash
# Processing Configuration
DEFAULT_CHUNK_SIZE=1000           # Default tokens per chunk
DEFAULT_CHUNK_OVERLAP=100         # Default overlap between chunks
MAX_CONTENT_LENGTH=35000          # Max chars in metadata
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIMENSION=3072

# Service Configuration
LOG_LEVEL=INFO                    # DEBUG, INFO, WARNING, ERROR
MAX_WORKERS=4                     # Background task workers
HOST=0.0.0.0                      # Service host
PORT=8000                         # Service port
CORS_ORIGINS=*                    # CORS allowed origins
```

## 📊 Monitoring and Observability

### Health Checks

The service provides comprehensive health monitoring:

- **`/health`**: Tests connectivity to OpenAI, Pinecone, and S3
- **`/`**: Basic service status and version information

### Logging

Structured logging with configurable levels:

```python
# Set log level via environment
LOG_LEVEL=DEBUG  # Shows detailed processing information
LOG_LEVEL=INFO   # Standard operational logging  
LOG_LEVEL=ERROR  # Only errors and critical issues
```

### Metrics

Key metrics to monitor:
- Processing time per PDF
- Chunk generation rate
- Embedding generation success rate
- S3 download success rate
- Pinecone upsert success rate

## 🔧 Development

### Local Development Setup

1. **Clone and setup:**
```bash
git clone <repository-url>
cd pdf-chunking-service
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies:**
```bash
pip install -r requirements-microservice.txt
```

3. **Set up environment:**
```bash
cp .env.microservice.example .env
# Edit .env with your API keys
```

4. **Run locally:**
```bash
python main.py
# Or with uvicorn:
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Testing

```bash
# Test health endpoint
curl http://localhost:8000/health

# Test PDF processing
curl -X POST http://localhost:8000/process-pdf-sync \
  -H "Content-Type: application/json" \
  -d '{
    "s3_bucket": "your-bucket",
    "s3_key": "path/to/file.pdf",
    "index_name": "your-index"
  }'
```

## 🔒 Security Considerations

### API Keys
- Store all API keys in environment variables
- Use secrets management in production (AWS Secrets Manager, HashiCorp Vault)
- Rotate keys regularly

### Network Security
- Configure CORS origins appropriately for production
- Use HTTPS in production
- Implement API rate limiting

### S3 Access
- Use IAM roles with minimal required permissions
- Enable S3 bucket logging
- Consider using presigned URLs with expiration

## 📈 Performance Optimization

### Chunking Performance
- Adjust `CHUNK_SIZE` based on your use case (smaller = more granular, larger = better context)
- Tune `CHUNK_OVERLAP` for semantic continuity
- Monitor token usage for cost optimization

### Embedding Performance
- Batch size is automatically optimized for OpenAI's token limits
- Consider using background processing for large documents
- Monitor OpenAI API rate limits

### Vector Database Performance
- Optimize Pinecone batch sizes based on document size
- Use appropriate Pinecone index configuration
- Monitor upsert performance and costs

## 🐛 Troubleshooting

### Common Issues

**"AWS credentials not configured"**
- Ensure `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` are set
- Verify IAM permissions for S3 access

**"Index dimension mismatch"**
- Ensure Pinecone index is created with dimension 3072 for `text-embedding-3-large`
- Verify `EMBEDDING_MODEL` and `EMBEDDING_DIMENSION` match your index

**"File not found in S3"**
- Verify S3 bucket and key are correct
- Check IAM permissions for the specific bucket/path
- Ensure file exists and is accessible

**High memory usage**
- Consider using background processing for large PDFs
- Reduce batch sizes if processing very large documents
- Monitor token limits for large documents

### Logs Analysis

Key log patterns to monitor:
```bash
# Successful processing
"Successfully processed X chunks from filename.pdf"

# S3 errors
"S3ServiceException: File not found"

# Processing errors  
"PDFProcessingException: Failed to process PDF"

# Vector service errors
"VectorServiceException: Failed to generate embeddings"
```

## 📄 License

This project is licensed under the terms specified in the LICENSE file.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For support and questions:
- Check the troubleshooting section above
- Review application logs for detailed error information
- Monitor health check endpoints for service status