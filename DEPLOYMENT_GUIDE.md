# PDF Chunking Microservice - Deployment Guide

## 🚀 Quick Start Deployment

### Prerequisites

1. **API Keys Required:**
   - OpenAI API key with access to embedding models
   - Pinecone API key with index creation permissions
   - AWS credentials with S3 read access

2. **Infrastructure Requirements:**
   - Docker (for containerized deployment)
   - Python 3.11+ (for local development)
   - 2GB+ RAM (for processing larger PDFs)
   - Network access to OpenAI, Pinecone, and AWS S3

### Step 1: Environment Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd pdf-chunking-microservice

# Copy environment template
cp .env.microservice.example .env

# Edit with your credentials
nano .env
```

Required environment variables:
```bash
OPENAI_API_KEY=sk-your-openai-api-key-here
PINECONE_API_KEY=your-pinecone-api-key-here
AWS_ACCESS_KEY_ID=your-aws-access-key-id
AWS_SECRET_ACCESS_KEY=your-aws-secret-access-key
AWS_REGION=us-east-1
DEFAULT_S3_BUCKET=your-pdf-bucket-name
```

### Step 2: Pinecone Index Setup

```bash
# Install dependencies first (if running locally)
pip install -r requirements-microservice.txt

# Create a Pinecone index for your vectors
python setup_pinecone_index.py create pdf-chunks

# Verify the index was created
python setup_pinecone_index.py list
```

### Step 3: Deploy with Docker

```bash
# Build the image
docker build -t pdf-chunker:latest .

# Run with Docker Compose (recommended)
docker-compose up -d

# Or run directly with Docker
docker run -d \
  --name pdf-chunker \
  -p 8000:8000 \
  --env-file .env \
  pdf-chunker:latest
```

### Step 4: Verify Deployment

```bash
# Check service health
curl http://localhost:8000/health

# Test with a sample PDF (update with your S3 details)
python test_api.py
```

## 🔧 Production Deployment Options

### Option 1: AWS ECS with Fargate

```bash
# 1. Push image to ECR
aws ecr create-repository --repository-name pdf-chunker
docker tag pdf-chunker:latest <account>.dkr.ecr.<region>.amazonaws.com/pdf-chunker:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/pdf-chunker:latest

# 2. Create ECS task definition (see ecs-task-definition.json)
aws ecs register-task-definition --cli-input-json file://ecs-task-definition.json

# 3. Create ECS service
aws ecs create-service \
  --cluster your-cluster \
  --service-name pdf-chunker \
  --task-definition pdf-chunker:1 \
  --desired-count 2 \
  --launch-type FARGATE
```

### Option 2: Kubernetes Deployment

```yaml
# Apply the Kubernetes manifests
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/secrets.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
```

### Option 3: Google Cloud Run

```bash
# Build and push to Google Container Registry
gcloud builds submit --tag gcr.io/your-project/pdf-chunker

# Deploy to Cloud Run
gcloud run deploy pdf-chunker \
  --image gcr.io/your-project/pdf-chunker \
  --platform managed \
  --region us-central1 \
  --memory 2Gi \
  --cpu 1 \
  --max-instances 10 \
  --set-env-vars OPENAI_API_KEY=your-key,PINECONE_API_KEY=your-key
```

### Option 4: Traditional Server Deployment

```bash
# On your server
git clone <repo-url>
cd pdf-chunking-microservice

# Setup Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-microservice.txt

# Configure environment
cp .env.microservice.example .env
# Edit .env with your credentials

# Run with Gunicorn (production WSGI server)
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# Or use the startup script
./start.sh
```

## 🔒 Security Configuration

### Environment Variables Security

**Development:**
```bash
# Use .env file (never commit to git)
echo ".env" >> .gitignore
```

**Production:**
```bash
# Use secrets management
# AWS: Systems Manager Parameter Store or Secrets Manager
# GCP: Secret Manager
# Azure: Key Vault
# Kubernetes: Secrets
```

### Network Security

```yaml
# Example nginx configuration for SSL termination
server {
    listen 443 ssl;
    server_name your-domain.com;
    
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    
    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### API Security

```python
# Consider adding API key authentication
# Add rate limiting
# Configure CORS appropriately for your domain
CORS_ORIGINS=https://your-domain.com,https://app.your-domain.com
```

## 📊 Monitoring Setup

### Application Metrics

```yaml
# Prometheus monitoring (example)
apiVersion: v1
kind: Service
metadata:
  name: pdf-chunker-metrics
  annotations:
    prometheus.io/scrape: "true"
    prometheus.io/port: "8000"
    prometheus.io/path: "/metrics"
```

### Health Check Monitoring

```bash
# Set up health check monitoring
# Check /health endpoint every 30 seconds
# Alert if service is down for > 2 minutes

# Example monitoring script
#!/bin/bash
while true; do
  if ! curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "$(date): Health check failed" >> /var/log/pdf-chunker-health.log
    # Send alert (email, Slack, PagerDuty, etc.)
  fi
  sleep 30
done
```

### Log Management

```yaml
# Example log shipping with Fluentd
apiVersion: v1
kind: ConfigMap
metadata:
  name: fluentd-config
data:
  fluent.conf: |
    <source>
      @type tail
      path /app/logs/*.log
      pos_file /var/log/fluentd-pdf-chunker.log.pos
      tag pdf-chunker.*
      format json
    </source>
    
    <match pdf-chunker.**>
      @type elasticsearch
      host elasticsearch.logging.svc.cluster.local
      port 9200
      index_name pdf-chunker
    </match>
```

## 🔧 Scaling Configuration

### Horizontal Scaling

```yaml
# Kubernetes HPA example
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: pdf-chunker-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: pdf-chunker
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

### Performance Tuning

```bash
# Environment variables for performance tuning
MAX_WORKERS=8                    # Increase for more concurrent processing
DEFAULT_CHUNK_SIZE=1500          # Larger chunks = fewer API calls
PINECONE_BATCH_SIZE=100          # Larger batches = better throughput
MAX_TOKENS_PER_BATCH=250000      # Increase if you have higher OpenAI limits
```

## 🚨 Troubleshooting

### Common Deployment Issues

**Service won't start:**
```bash
# Check logs
docker logs pdf-chunker

# Common issues:
# 1. Missing environment variables
# 2. Invalid API keys
# 3. Pinecone index doesn't exist
# 4. AWS credentials incorrect
```

**High memory usage:**
```bash
# Monitor memory usage
docker stats pdf-chunker

# Solutions:
# 1. Process smaller PDFs
# 2. Reduce batch sizes
# 3. Use background processing
# 4. Increase container memory limits
```

**Slow processing:**
```bash
# Check bottlenecks:
# 1. S3 download speed (check AWS region)
# 2. OpenAI API rate limits
# 3. Pinecone upsert performance
# 4. PDF complexity/size

# Monitor processing times in logs
grep "Successfully processed" /app/logs/app.log
```

### Health Check Failures

```bash
# Debug health check issues
curl -v http://localhost:8000/health

# Common causes:
# 1. OpenAI API key invalid/expired
# 2. Pinecone service unavailable
# 3. AWS credentials expired
# 4. Network connectivity issues
```

## 📈 Cost Optimization

### API Usage Optimization

```bash
# Monitor token usage for cost optimization
# OpenAI charges per token for embeddings
# Pinecone charges per vector stored and queried

# Optimize chunk size for your use case:
# Smaller chunks = more API calls = higher cost
# Larger chunks = fewer calls but less granular search

# Recommended starting point:
DEFAULT_CHUNK_SIZE=1000
DEFAULT_CHUNK_OVERLAP=100
```

### Infrastructure Costs

```bash
# Use spot instances for non-critical workloads
# Auto-scale based on demand
# Consider regional deployment for better S3 performance
# Monitor and set billing alerts
```

## 🔄 Backup and Recovery

### Data Backup

```bash
# Pinecone vectors are your primary data
# Consider backing up:
# 1. Original PDFs in S3 (with versioning)
# 2. Processing metadata/logs
# 3. Configuration and environment settings

# Pinecone doesn't have native backup - vectors can be re-generated
# Keep track of processed files to avoid reprocessing
```

### Disaster Recovery

```bash
# Recovery plan:
# 1. Redeploy service from git repository
# 2. Restore environment configuration
# 3. Recreate Pinecone indexes if needed
# 4. Reprocess PDFs from S3 if vectors are lost

# Test recovery procedures regularly
```

This deployment guide provides comprehensive instructions for deploying the PDF Chunking Microservice in various environments with proper security, monitoring, and scaling considerations.