
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
from typing import List

from transformers import AutoTokenizer

tinyllama_tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

def token_size(text: str) -> int:
    return len(tinyllama_tokenizer.encode(text))

def load_markdown_files(file_paths: List[str]) -> List[Document]:
    """Load markdown files & return as LangChain Documents."""
    documents = []
    
    for file_path in file_paths:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                
            # Create a Document with metadata
            doc = Document(
                page_content=content,
                metadata={
                    "source": file_path,
                    "filename": os.path.basename(file_path)
                }
            )
            documents.append(doc)
            print(f"✅ Loaded: {file_path}")
            
        except FileNotFoundError:
            print(f"❌ File not found: {file_path}")
        except Exception as e:
            print(f"❌ Error loading {file_path}: {str(e)}")
    
    return documents

def chunk_documents_with_headers(documents: List[Document]) -> List[Document]:

    # Define headers to split on (h1, h2, h3, h4, h5, h6)
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"), 
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
        ("######", "Header 6"),
    ]
    
    # Initialize markdown header splitter
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False  # Keep headers in chunks for context
    )
    
    all_chunks = []
    
    for doc in documents:
        # Split by headers first
        header_splits = markdown_splitter.split_text(doc.page_content)
        
        # Add original metadata to each chunk
        for chunk in header_splits:
            chunk.metadata.update(doc.metadata)
            all_chunks.append(chunk)
    
    return all_chunks

def chunk_documents_recursive(documents: List[Document], 
                            chunk_size: int = 1000, 
                            chunk_overlap: int = 200) -> List[Document]:
    """
    Chunk documents using recursive character splitting.
    """
    # Initialize recursive character text splitter
    # Optimized for Tiny Llama's context window
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=token_size,
        separators=[
            "\n\n",  # Double new lines (paragraphs)
            "\n",    # Single new lines
            " ",     # Spaces
            ".",     # Sentences
            ",",     # Clauses
            "",      # Characters
        ],
        is_separator_regex=False,
    )
    
    all_chunks = []
    
    for doc in documents:
        # Split the document
        chunks = text_splitter.split_documents([doc])
        all_chunks.extend(chunks)
    
    return all_chunks

def hybrid_chunking(documents: List[Document], 
                   chunk_size: int = 800, 
                   chunk_overlap: int = 150) -> List[Document]:
    """
    Hybrid approach: First split by headers, then by character count if chunks are too large.
    """
    # Step 1: Split by headers
    header_chunks = chunk_documents_with_headers(documents)
    
    # Step 2: Further split large chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=token_size,
        separators=["\n\n", "\n", " ", ".", ",", ""],
        is_separator_regex=False,
    )
    
    final_chunks = []
    
    for chunk in header_chunks:
        if token_size(chunk.page_content) <= chunk_size:
            # Chunk is already small enough
            final_chunks.append(chunk)
        else:
            # Split large chunks further
            sub_chunk = text_splitter.split_documents([chunk])
            final_chunks.extend(sub_chunk)
    
    return final_chunks

def print_sample_chunks(chunks: List[Document], num_samples: int = 3):
    """Print sample chunks to see the content"""
    print(f"\n{'='*60}")
    print(f"📝 SAMPLE CHUNKS (Showing first {min(num_samples, len(chunks))})")
    print(f"{'='*60}")
    
    for i, chunk in enumerate(chunks[:num_samples]):
        print(f"\n--- CHUNK {i+1} ---")
        print(f"Source: {chunk.metadata.get('source', 'Unknown')}")
        print(f"Size: {token_size(chunk.page_content)} Tokens")
        
        # Print metadata if available
        if 'Header 1' in chunk.metadata:
            print(f"Header 1: {chunk.metadata['Header 1']}")
        if 'Header 2' in chunk.metadata:
            print(f"Header 2: {chunk.metadata['Header 2']}")
        if 'Header 3' in chunk.metadata:
            print(f"Header 3: {chunk.metadata['Header 3']}")
        if 'Header 4' in chunk.metadata:
            print(f"Header 4: {chunk.metadata['Header 4']}")
        if 'Header 5' in chunk.metadata:
            print(f"Header 5: {chunk.metadata['Header 5']}")
        if 'Header 6' in chunk.metadata:
            print(f"Header 6: {chunk.metadata['Header 6']}")
            
        print(f"\nContent Preview:")
        # Show first 300 characters
        content_preview = chunk.page_content[:369]
        if len(chunk.page_content) > 369:
            content_preview += "..."
        print(content_preview)
        print(f"\n{'-'*60}")

def main():

    # Define your Markdown files here!
    markdown_files = [
        "data_base\jac_book\chapter_1.md",  # Your Jac introduction file
        "data_base\jac_book\chapter_2.md",
        "data_base\jac_book\chapter_3.md",
        "data_base\jac_book\chapter_4.md",
        "data_base\jac_book\chapter_5.md",
        "data_base\jac_book\chapter_6.md",
        "data_base\jac_book\chapter_7.md",
        "data_base\jac_book\chapter_8.md",
        "data_base\jac_book\chapter_9.md",
        "data_base\jac_book\chapter_10.md",
        "data_base\jac_book\chapter_11.md",
        "data_base\jac_book\chapter_12.md",
        "data_base\jac_book\chapter_13.md",
        "data_base\jac_book\chapter_14.md",
        "data_base\jac_book\chapter_15.md",
        "data_base\jac_book\chapter_16.md",
        "data_base\jac_book\chapter_17.md",
        "data_base\jac_book\chapter_18.md",   
        "data_base\jac_book\chapter_19.md",
        "data_base\jac_book\chapter_20.md"
    ]
    
    print("🚀 Start Markdown Document Chunking")
    print("="*60)
    
    # Load documents
    print("📂 Loading documents...")
    documents = load_markdown_files(markdown_files)
    
    if not documents:
        print("❌ No documents loaded. Plz check file paths.")
        return
    
    print(f"✅ Loaded {len(documents)} documents")
    
    # # Strategy 1: Header-based Chunking
    # print(f"\n{'='*60}")
    # print("🔄 Strategy 1: Header-based Chunking")
    # print("="*60)
    
    # header_chunks = chunk_documents_with_headers(documents)
    # print_sample_chunks(header_chunks, 2)
    
    # # Strategy 2: Recursive Character Chunking
    # print(f"\n{'='*60}")
    # print("🔄 Strategy 2: Recursive Character Chunking")
    # print("="*60)
    
    # recursive_chunks = chunk_documents_recursive(documents, chunk_size=800, chunk_overlap=150)
    # print_sample_chunks(recursive_chunks, 2)
    
    # Strategy 3: Hybrid Chunking (Recommended)
    print(f"\n{'='*60}")
    print("🔄 Chunking Strategy 3: Hybrid (Recommended)")
    print("="*60)
    
    hybrid_chunks = hybrid_chunking(documents, chunk_size=800, chunk_overlap=150)
    print_sample_chunks(hybrid_chunks, 3)
    
    return hybrid_chunks

if __name__ == "__main__":
    chunks = main()
