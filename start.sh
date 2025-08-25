#!/bin/bash

# PDF Chunking Microservice Startup Script

set -e

echo "🚀 Starting PDF Chunking Microservice..."

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  Warning: .env file not found. Copying from example..."
    if [ -f .env.microservice.example ]; then
        cp .env.microservice.example .env
        echo "📝 Please edit .env file with your API keys before running again."
        exit 1
    else
        echo "❌ .env.microservice.example not found!"
        exit 1
    fi
fi

# Load environment variables
source .env

# Check required environment variables
required_vars=("OPENAI_API_KEY" "PINECONE_API_KEY" "AWS_ACCESS_KEY_ID" "AWS_SECRET_ACCESS_KEY")
missing_vars=()

for var in "${required_vars[@]}"; do
    if [ -z "${!var}" ]; then
        missing_vars+=("$var")
    fi
done

if [ ${#missing_vars[@]} -ne 0 ]; then
    echo "❌ Missing required environment variables:"
    printf '   - %s\n' "${missing_vars[@]}"
    echo "Please set these in your .env file."
    exit 1
fi

echo "✅ Environment variables validated"

# Set default values
export HOST=${HOST:-"0.0.0.0"}
export PORT=${PORT:-8000}
export LOG_LEVEL=${LOG_LEVEL:-"INFO"}
export WORKERS=${MAX_WORKERS:-4}

echo "🔧 Configuration:"
echo "   Host: $HOST"
echo "   Port: $PORT"
echo "   Log Level: $LOG_LEVEL"
echo "   Workers: $WORKERS"

# Create logs directory if it doesn't exist
mkdir -p logs

# Start the service
echo "🎯 Starting service on http://$HOST:$PORT"
echo "📊 Health check: http://$HOST:$PORT/health"
echo "📚 API docs: http://$HOST:$PORT/docs"
echo ""

if command -v uvicorn &> /dev/null; then
    uvicorn main:app --host "$HOST" --port "$PORT" --log-level "$(echo $LOG_LEVEL | tr '[:upper:]' '[:lower:]')"
else
    echo "❌ uvicorn not found. Please install with: pip install uvicorn"
    exit 1
fi