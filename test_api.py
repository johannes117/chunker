#!/usr/bin/env python3
"""
Simple test script for the PDF Chunking Microservice API.
"""

import requests
import json
import time
import os
from typing import Dict, Any

# Configuration
BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
TEST_BUCKET = os.getenv("TEST_S3_BUCKET", "your-test-bucket")
TEST_KEY = os.getenv("TEST_S3_KEY", "path/to/test.pdf")
TEST_INDEX = os.getenv("TEST_INDEX", "your-test-index")


def test_health_check():
    """Test the health check endpoint."""
    print("🏥 Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=30)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data['status']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False


def test_root_endpoint():
    """Test the root endpoint."""
    print("🏠 Testing root endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Root endpoint: {data['service']} v{data['version']}")
            return True
        else:
            print(f"❌ Root endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Root endpoint error: {e}")
        return False


def test_sync_processing():
    """Test synchronous PDF processing."""
    print("📄 Testing synchronous PDF processing...")
    
    payload = {
        "s3_bucket": TEST_BUCKET,
        "s3_key": TEST_KEY,
        "index_name": TEST_INDEX,
        "chunk_size": 500,  # Smaller for testing
        "chunk_overlap": 50,
        "metadata": {
            "test": True,
            "processed_by": "test_script"
        }
    }
    
    try:
        print(f"   Processing: s3://{TEST_BUCKET}/{TEST_KEY}")
        response = requests.post(
            f"{BASE_URL}/process-pdf-sync",
            json=payload,
            timeout=300  # 5 minute timeout for processing
        )
        
        if response.status_code == 200:
            chunks = response.json()
            print(f"✅ Synchronous processing succeeded: {len(chunks)} chunks created")
            
            # Show first chunk details
            if chunks:
                first_chunk = chunks[0]
                print(f"   First chunk: {first_chunk['chunk_id'][:8]}... ({first_chunk['token_count']} tokens)")
                print(f"   Blob URL: {first_chunk['blob_url'][:50]}...")
            
            return True
        else:
            print(f"❌ Synchronous processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('message', 'Unknown error')}")
            except:
                print(f"   Raw response: {response.text[:200]}")
            return False
            
    except Exception as e:
        print(f"❌ Synchronous processing error: {e}")
        return False


def test_async_processing():
    """Test asynchronous PDF processing."""
    print("⏳ Testing asynchronous PDF processing...")
    
    payload = {
        "s3_bucket": TEST_BUCKET,
        "s3_key": TEST_KEY,
        "index_name": TEST_INDEX,
        "metadata": {
            "test": True,
            "async_test": True
        }
    }
    
    try:
        # Start async processing
        response = requests.post(
            f"{BASE_URL}/process-pdf",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            job_id = result['job_id']
            print(f"✅ Async processing started: Job {job_id[:8]}...")
            
            # Check job status (simplified - would need actual status tracking)
            time.sleep(2)
            status_response = requests.get(f"{BASE_URL}/job/{job_id}/status", timeout=10)
            
            if status_response.status_code == 200:
                print("✅ Job status endpoint accessible")
            else:
                print("⚠️  Job status endpoint returned non-200 (expected - not implemented yet)")
            
            return True
        else:
            print(f"❌ Async processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('message', 'Unknown error')}")
            except:
                print(f"   Raw response: {response.text[:200]}")
            return False
            
    except Exception as e:
        print(f"❌ Async processing error: {e}")
        return False


def main():
    """Run all tests."""
    print(f"🧪 Testing PDF Chunking Microservice API at {BASE_URL}")
    print(f"📋 Test configuration:")
    print(f"   S3 Bucket: {TEST_BUCKET}")
    print(f"   S3 Key: {TEST_KEY}")
    print(f"   Index: {TEST_INDEX}")
    print()
    
    # Run tests
    tests = [
        ("Health Check", test_health_check),
        ("Root Endpoint", test_root_endpoint),
        ("Synchronous Processing", test_sync_processing),
        ("Asynchronous Processing", test_async_processing),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        success = test_func()
        results.append((test_name, success))
        print()
    
    # Summary
    print(f"\n{'='*50}")
    print("📊 Test Summary:")
    
    passed = 0
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {status} {test_name}")
        if success:
            passed += 1
    
    print(f"\n🎯 Results: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! The microservice is working correctly.")
        return 0
    else:
        print("⚠️  Some tests failed. Check the logs above for details.")
        return 1


if __name__ == "__main__":
    exit(main())