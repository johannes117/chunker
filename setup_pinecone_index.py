#!/usr/bin/env python3
"""
Utility script to create and configure Pinecone indexes for the PDF Chunking Microservice.
"""

import os
import sys
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def create_index(index_name: str, dimension: int = 3072, metric: str = "cosine", cloud: str = "aws", region: str = "us-east-1"):
    """
    Create a new Pinecone index with the specified configuration.
    
    Args:
        index_name: Name of the index to create
        dimension: Vector dimension (3072 for text-embedding-3-large)
        metric: Distance metric (cosine, euclidean, dotproduct)
        cloud: Cloud provider (aws, gcp, azure)
        region: Cloud region
    """
    # Initialize Pinecone
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("❌ PINECONE_API_KEY environment variable is required")
        return False
    
    try:
        pc = Pinecone(api_key=api_key)
        
        # Check if index already exists
        existing_indexes = [index.name for index in pc.list_indexes()]
        
        if index_name in existing_indexes:
            print(f"⚠️  Index '{index_name}' already exists")
            
            # Get index description
            index_desc = pc.describe_index(index_name)
            print(f"   Dimension: {index_desc.dimension}")
            print(f"   Metric: {index_desc.metric}")
            print(f"   Status: {index_desc.status}")
            
            if index_desc.dimension != dimension:
                print(f"❌ Existing index has dimension {index_desc.dimension}, but {dimension} is required")
                print("   You may need to delete the existing index and recreate it")
                return False
            else:
                print("✅ Existing index configuration is compatible")
                return True
        
        # Create new index
        print(f"🔧 Creating index '{index_name}'...")
        print(f"   Dimension: {dimension}")
        print(f"   Metric: {metric}")
        print(f"   Cloud: {cloud}")
        print(f"   Region: {region}")
        
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(
                cloud=cloud,
                region=region
            )
        )
        
        print(f"✅ Index '{index_name}' created successfully!")
        print("⏳ Note: It may take a few minutes for the index to be fully ready")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating index: {e}")
        return False


def list_indexes():
    """List all existing Pinecone indexes."""
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("❌ PINECONE_API_KEY environment variable is required")
        return False
    
    try:
        pc = Pinecone(api_key=api_key)
        indexes = pc.list_indexes()
        
        if not indexes:
            print("📋 No indexes found")
            return True
        
        print("📋 Existing indexes:")
        for index in indexes:
            print(f"   • {index.name}")
            try:
                desc = pc.describe_index(index.name)
                print(f"     Dimension: {desc.dimension}, Metric: {desc.metric}, Status: {desc.status}")
            except Exception as e:
                print(f"     Error getting details: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error listing indexes: {e}")
        return False


def delete_index(index_name: str):
    """Delete a Pinecone index."""
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("❌ PINECONE_API_KEY environment variable is required")
        return False
    
    try:
        pc = Pinecone(api_key=api_key)
        
        # Confirm deletion
        print(f"⚠️  Are you sure you want to delete index '{index_name}'?")
        print("   This action cannot be undone and will permanently delete all vectors.")
        confirm = input("   Type 'yes' to confirm: ")
        
        if confirm.lower() != 'yes':
            print("❌ Deletion cancelled")
            return False
        
        print(f"🗑️  Deleting index '{index_name}'...")
        pc.delete_index(index_name)
        print(f"✅ Index '{index_name}' deleted successfully!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error deleting index: {e}")
        return False


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("🔧 Pinecone Index Management for PDF Chunking Microservice")
        print()
        print("Usage:")
        print("  python setup_pinecone_index.py list")
        print("  python setup_pinecone_index.py create <index_name> [dimension] [metric]")
        print("  python setup_pinecone_index.py delete <index_name>")
        print()
        print("Examples:")
        print("  python setup_pinecone_index.py list")
        print("  python setup_pinecone_index.py create pdf-chunks")
        print("  python setup_pinecone_index.py create pdf-chunks 3072 cosine")
        print("  python setup_pinecone_index.py delete old-index")
        print()
        print("Default configuration:")
        print("  Dimension: 3072 (for text-embedding-3-large)")
        print("  Metric: cosine")
        print("  Cloud: aws")
        print("  Region: us-east-1")
        return 1
    
    command = sys.argv[1].lower()
    
    if command == "list":
        success = list_indexes()
        
    elif command == "create":
        if len(sys.argv) < 3:
            print("❌ Index name is required for create command")
            return 1
        
        index_name = sys.argv[2]
        dimension = int(sys.argv[3]) if len(sys.argv) > 3 else 3072
        metric = sys.argv[4] if len(sys.argv) > 4 else "cosine"
        
        success = create_index(index_name, dimension, metric)
        
    elif command == "delete":
        if len(sys.argv) < 3:
            print("❌ Index name is required for delete command")
            return 1
        
        index_name = sys.argv[2]
        success = delete_index(index_name)
        
    else:
        print(f"❌ Unknown command: {command}")
        print("Available commands: list, create, delete")
        return 1
    
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())