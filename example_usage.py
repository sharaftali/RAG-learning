"""
Example script demonstrating how to use the RAG API.
"""
import requests
import json
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000/api/v1"


def upload_pdf(pdf_path: str):
    """Upload a PDF file to the RAG system."""
    print(f"Uploading PDF: {pdf_path}")
    
    with open(pdf_path, "rb") as f:
        files = {"file": (Path(pdf_path).name, f, "application/pdf")}
        response = requests.post(f"{BASE_URL}/upload", files=files)
    
    if response.status_code == 200:
        print("✓ Upload successful!")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"✗ Upload failed: {response.status_code}")
        print(response.text)
    
    return response


def query_rag(query: str, top_k: int = 3):
    """Query the RAG system."""
    print(f"\nQuerying: {query}")
    
    payload = {
        "query": query,
        "top_k": top_k
    }
    
    response = requests.post(f"{BASE_URL}/query", json=payload)
    
    if response.status_code == 200:
        print("✓ Query successful!")
        result = response.json()
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources ({len(result['sources'])}):")
        for i, source in enumerate(result['sources'], 1):
            print(f"\n  {i}. Page {source['page']} (Score: {source['score']:.4f})")
            print(f"     {source['content'][:200]}...")
    else:
        print(f"✗ Query failed: {response.status_code}")
        print(response.text)
    
    return response


def get_collection_info():
    """Get information about the vector store collection."""
    print("\nGetting collection info...")
    
    response = requests.get(f"{BASE_URL}/collection/info")
    
    if response.status_code == 200:
        print("✓ Collection info retrieved!")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"✗ Failed: {response.status_code}")
        print(response.text)
    
    return response


def health_check():
    """Check API health."""
    print("Checking API health...")
    
    response = requests.get(f"{BASE_URL}/health")
    
    if response.status_code == 200:
        print("✓ API is healthy!")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"✗ API health check failed: {response.status_code}")
    
    return response


if __name__ == "__main__":
    # Check if API is running
    try:
        health_check()
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to API. Make sure the server is running:")
        print("  python main.py")
        exit(1)
    
    # Example usage
    print("\n" + "="*50)
    print("RAG System Example Usage")
    print("="*50)
    
    # Upload a PDF (uncomment and provide path)
    # pdf_path = "path/to/your/document.pdf"
    # upload_pdf(pdf_path)
    
    # Get collection info
    get_collection_info()
    
    # Query examples
    queries = [
        "What is the main topic of the document?",
        "Summarize the key points",
        "What are the important details?"
    ]
    
    for query in queries:
        query_rag(query)
        print("\n" + "-"*50)
