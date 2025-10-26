import os
from typing import List, Dict, Any
import hashlib
from tqdm import tqdm
import time

from chunk import main as get_chunks
from dotenv import load_dotenv

# Pinecone imports
from pinecone import Pinecone, ServerlessSpec

# Embedding imports
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# LangChain imports
from langchain_core.documents import Document

# Import your existing chunking functions

load_dotenv()

class PineconeRAGStore:
    def __init__(self, 
                 pinecone_api_key: str,
                 index_name: str = "jac-book-RAG",
                 model: str = "all-mpnet-base-v2",
                 dimension: int = 768):
        """
        Initialize Pinecone RAG storage system

        """
        self.pinecone_api_key = pinecone_api_key
        self.index_name = index_name
        self.dimension = dimension
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=pinecone_api_key)
        
        # Initialize embedding model
        self.model = SentenceTransformer(model)
        print(f"✅ Loaded embedding model: {model}")
        
        # Initialize or connect to index
        self.index = self.setup_index()
        
    def setup_index(self):
        """Create or connect to Pinecone index"""
        print(f"🔄 Setting up Pinecone index: {self.index_name}")
        
        # Check if index exists
        if not self.pc.has_index(self.index_name):
            print(f"📝 Creating new index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print("✅ Index created successfully")
            
            # Wait for index to be ready
            while not self.pc.describe_index(self.index_name).status.ready:
                print("⏳ Waiting for index to be ready...")
                time.sleep(2)

        else:
            print(f"✅ Index {self.index_name} already exists")
        
        # host = self.pc.describe_index(self.index_name).host

        return self.pc.Index(self.index_name)
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        print(f"🔄 Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
    
    def create_chunk_id(self, chunk: Document, chunk_index: int) -> str:
        """Create a unique ID for each chunk."""
        # Use source file + chunk index + content hash for uniqueness
        source = chunk.metadata.get('source', 'unknown')
        content_hash = hashlib.md5(chunk.page_content.encode()).hexdigest()[:8]
        return f"{os.path.basename(source)}_{chunk_index}_{content_hash}"
    
    def prepare_vectors(self, chunks: List[Document]) -> List[Dict[str, Any]]:
        """Prepare vectors for Pinecone upsert."""
        print("🔄 Preparing vectors for Pinecone...")
        
        # Extract text content
        texts = [chunk.page_content for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts)
        
        # Prepare vectors
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vector_id = self.create_chunk_id(chunk, i)
            
            # Prepare metadata (Pinecone has metadata size limits)
            metadata = {
                "source": chunk.metadata.get('source', ''),
                "filename": chunk.metadata.get('filename', ''),
                "chunk_index": i,
                "text": chunk.page_content[:1000],  # First 1000 chars for preview
                "token_count": len(chunk.page_content.split()),  # Rough token count
            }
            
            # Add header metadata if available
            for header_level in ['Header 1', 'Header 2', 'Header 3', 'Header 4']:
                if header_level in chunk.metadata:
                    metadata[header_level.lower().replace(' ', '_')] = chunk.metadata[header_level]
            
            vector = {
                "id": vector_id,
                "values": embedding,
                "metadata": metadata
            }
            vectors.append(vector)
        
        return vectors
    
    def store_chunks(self, chunks: List[Document], batch_size: int = 100):
        """Store chunks in Pinecone."""
        print(f"🚀 Storing {len(chunks)} chunks in Pinecone...")
        
        # Prepare vectors
        vectors = self.prepare_vectors(chunks)
        
        # Upload in batches
        for i in tqdm(range(0, len(vectors), batch_size), desc="Uploading batches"):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
        
        print("✅ All chunks stored successfully!")
        
        # Print index stats
        time.sleep(2)  # Wait for stats to update
        stats = self.index.describe_index_stats()
        print(f"📊 Index stats: {stats.total_vector_count} vectors stored")
    
    def search(self, query: str, top_k: int = 5, include_metadata: bool = True) -> List[Dict]:
        """Search for similar chunks."""
        print(f"🔍 Searching for: '{query}'")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        
        # Search Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=include_metadata
        )
        
        return results.matches
    
    def delete_all(self):
        """Delete all vectors from the index."""
        print("⚠️  Deleting all vectors from index...")
        self.index.delete(delete_all=True)
        print("✅ All vectors deleted")

# Alternative: OpenAI Embeddings Class
class PineconeRAGStoreOpenAI(PineconeRAGStore):
    def __init__(self, 
                 pinecone_api_key: str,
                 openai_api_key: str,
                 index_name: str = "jac-book-rag-openai",
                 embedding_model: str = "text-embedding-3-small",
                 dimension: int = 1536):
        """
        Initialize Pinecone RAG storage with OpenAI embeddings.
        """
        from openai import OpenAI
        
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.openai_model = embedding_model
        
        # Initialize parent class without embedding model
        self.api_key = pinecone_api_key
        self.index_name = index_name
        self.dimension = dimension
        
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index = self._setup_index()
        
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        print(f"🔄 Generating OpenAI embeddings for {len(texts)} texts...")
        
        embeddings = []
        batch_size = 100  # OpenAI rate limits
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            response = self.openai_client.embeddings.create(
                model=self.openai_model,
                input=batch
            )
            batch_embeddings = [data.embedding for data in response.data]
            embeddings.extend(batch_embeddings)
            
            # Rate limiting
            time.sleep(0.1)
        
        return embeddings

def main():
    """Main function to store chunks in Pinecone."""
    
    # Configuration
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY") # Set your API key
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")     # Optional for OpenAI embeddings
    
    if not PINECONE_API_KEY:
        print("❌ Please set PINECONE_API_KEY environment variable")
        return
    
    # Your chunks from chunk.py
    chunks = get_chunks()
   
    if not chunks:
        print("❌ No chunks found. Please run your chunking script first!")
        return
    
    # Choose Embedding strategy
    use_openai_embedding = False # Set to True for OpenAI embeddings
    
    if use_openai_embedding and OPENAI_API_KEY:
        # Using OpenAI embeddings
        rag_store = PineconeRAGStoreOpenAI(
            pinecone_api_key=PINECONE_API_KEY,
            openai_api_key=OPENAI_API_KEY,
            index_name="jac-book-RAG-openai"
        )
    else:
        # Using free Sentence Transformers
        rag_store = PineconeRAGStore(
            pinecone_api_key=PINECONE_API_KEY,
            index_name="jac-book-RAG"
        )
    
    # Store chunks
    rag_store.store_chunks(chunks)
    
    # Test search
    print(f"\n{"="*60}")
    print("🔍 Testing search functionality...")
    test_query = "What is Jac programming language?"
    results = rag_store.search(test_query, top_k=3)
    
    print(f"\nSearch results for: '{test_query}'")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} (Score: {result.score:.4f}) ---")
        print(f"Source: {result.metadata.get('filename', 'Unknown')}")
        if 'header_1' in result.metadata:
            print(f"Section: {result.metadata['header_1']}")
        print(f"Preview: {result.metadata.get('text', '')[:200]}...")
    
    return rag_store

if __name__ == "__main__": 
    rag_store = main()
