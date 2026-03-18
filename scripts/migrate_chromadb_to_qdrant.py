"""
Migration script to move data from ChromaDB to Qdrant with category-based collections
"""
import os
import sys
from typing import Dict, List, Any, Optional

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from app.core.config import settings
from app.services.vector_store_service import VectorStoreService


def extract_category_from_metadata(metadata: Dict[str, Any]) -> str:
    """Extract category from document metadata, default to general_knowledge"""
    category = metadata.get("category", "general_knowledge")
    
    # Validate category
    if category not in settings.DOCUMENT_CATEGORIES:
        # Try to infer from metadata
        if "technical" in str(metadata).lower() or "api" in str(metadata).lower() or "code" in str(metadata).lower():
            category = "technical_docs"
        elif "financial" in str(metadata).lower() or "finance" in str(metadata).lower() or "stock" in str(metadata).lower():
            category = "financial_data"
        else:
            category = "general_knowledge"
    
    return category


def migrate_chromadb_to_qdrant(
    chromadb_path: Optional[str] = None,
    batch_size: int = 100,
    category_mapping: Optional[Dict[str, str]] = None
):
    """
    Migrate documents from ChromaDB to Qdrant with category-based collections
    
    Args:
        chromadb_path: Path to ChromaDB database (defaults to settings.VECTOR_DB_PATH)
        batch_size: Number of documents to process in each batch
        category_mapping: Optional mapping function or dict for categorizing documents
    """
    print("Starting ChromaDB to Qdrant migration...")
    
    # Initialize ChromaDB
    chromadb_path = chromadb_path or settings.VECTOR_DB_PATH
    embedding_model = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    
    print(f"Loading ChromaDB from {chromadb_path}...")
    try:
        chroma_store = Chroma(
            persist_directory=chromadb_path,
            embedding_function=embedding_model
        )
    except Exception as e:
        print(f"Error loading ChromaDB: {e}")
        print("If ChromaDB is empty or doesn't exist, migration will be skipped.")
        return
    
    # Initialize Qdrant
    print("Initializing Qdrant vector store service...")
    qdrant_service = VectorStoreService()
    
    # Get all documents from ChromaDB
    print("Retrieving all documents from ChromaDB...")
    try:
        # Get all documents using similarity search with a dummy query
        # This is a workaround since ChromaDB doesn't have a direct "get all" method
        all_documents = []
        
        # Try to get collection info
        collection = chroma_store._collection
        if hasattr(collection, 'get') and hasattr(collection, 'count'):
            count = collection.count()
            print(f"Found {count} documents in ChromaDB")
            
            if count > 0:
                # Get all IDs
                results = collection.get(include=["documents", "metadatas", "embeddings"])
                
                if results and "ids" in results:
                    ids = results["ids"]
                    documents = results.get("documents", [])
                    metadatas = results.get("metadatas", [])
                    
                    for i, doc_id in enumerate(ids):
                        content = documents[i] if i < len(documents) else ""
                        metadata = metadatas[i] if i < len(metadatas) else {}
                        
                        all_documents.append({
                            "id": doc_id,
                            "content": content,
                            "metadata": metadata or {}
                        })
        else:
            print("Warning: Could not directly access ChromaDB collection. Trying alternative method...")
            # Alternative: Try to retrieve documents using queries
            # This is less reliable but works for smaller databases
            print("Alternative migration method not fully implemented.")
            print("Please ensure ChromaDB collection is accessible or manually migrate documents.")
            return
            
    except Exception as e:
        print(f"Error retrieving documents from ChromaDB: {e}")
        print("Migration may be incomplete. Please check your ChromaDB setup.")
        return
    
    if not all_documents:
        print("No documents found in ChromaDB. Migration complete (nothing to migrate).")
        return
    
    print(f"Migrating {len(all_documents)} documents to Qdrant...")
    
    # Group documents by category
    documents_by_category: Dict[str, List[Dict[str, Any]]] = {
        category: [] for category in settings.DOCUMENT_CATEGORIES
    }
    
    for doc in all_documents:
        category = extract_category_from_metadata(doc["metadata"])
        if category_mapping and category in category_mapping:
            category = category_mapping[category]
        
        documents_by_category[category].append(doc)
    
    # Migrate documents category by category
    total_migrated = 0
    for category, docs in documents_by_category.items():
        if not docs:
            continue
        
        print(f"\nMigrating {len(docs)} documents to category '{category}'...")
        
        # Process in batches
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i+batch_size]
            texts = [doc["content"] for doc in batch]
            metadatas = [doc["metadata"] for doc in batch]
            
            try:
                doc_ids = qdrant_service.add_documents(
                    texts=texts,
                    category=category,
                    metadatas=metadatas
                )
                total_migrated += len(doc_ids)
                print(f"  Migrated batch {i//batch_size + 1}: {len(doc_ids)} documents")
            except Exception as e:
                print(f"  Error migrating batch {i//batch_size + 1}: {e}")
                continue
    
    print(f"\nMigration complete! Migrated {total_migrated} documents to Qdrant.")
    
    # Print summary by category
    print("\nMigration summary by category:")
    for category in settings.DOCUMENT_CATEGORIES:
        count = len(documents_by_category[category])
        if count > 0:
            collection_info = qdrant_service.get_collection_info(category)
            print(f"  {category}: {count} documents (Qdrant has {collection_info.get('points_count', 0)} points)")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Migrate data from ChromaDB to Qdrant")
    parser.add_argument(
        "--chromadb-path",
        type=str,
        default=None,
        help="Path to ChromaDB database (defaults to settings.VECTOR_DB_PATH)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of documents to process in each batch (default: 100)"
    )
    
    args = parser.parse_args()
    
    migrate_chromadb_to_qdrant(
        chromadb_path=args.chromadb_path,
        batch_size=args.batch_size
    )

