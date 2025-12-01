# Step 4: Create the knowledge base
#%%writefile medassistai/knowledge_base/vector_store.py

"""
Medical Knowledge Base with Vector Store
Manages medical knowledge retrieval and storage
"""

import json
import pickle
from typing import List, Dict, Any, Optional
import numpy as np
from datetime import datetime
import os

from sentence_transformers import SentenceTransformer
import faiss

from ..config import config

class MedicalKnowledgeBase:
    """Medical knowledge base with vector search capabilities"""
    
    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or config.vector_store.persist_directory
        self.embedding_model = SentenceTransformer(config.vector_store.embedding_model)
        
        # Initialize FAISS index
        self.vector_dimension = 768  # Default for all-mpnet-base-v2
        self.index = faiss.IndexFlatL2(self.vector_dimension)
        
        # Store documents and metadata
        self.documents = []  # List of Document objects
        self.metadata = []   # List of metadata dicts
        
        # Cache for embeddings
        self.embedding_cache = {}
        
        # Load existing knowledge base if exists
        self._load_from_disk()
    
    class Document:
        """Internal document representation"""
        def __init__(self, content: str, metadata: Dict[str, Any] = None):
            self.content = content
            self.metadata = metadata or {}
            self.embedding = None
            self.id = len(self.metadata.get('id', 0))
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Add documents to the knowledge base
        
        Args:
            documents: List of dicts with 'content' and optional 'metadata'
        """
        print(f"📚 Adding {len(documents)} documents to knowledge base...")
        
        for doc_data in documents:
            document = self.Document(
                content=doc_data['content'],
                metadata=doc_data.get('metadata', {})
            )
            
            # Generate embedding
            embedding = self._get_embedding(document.content)
            document.embedding = embedding
            
            # Add to index
            self.index.add(np.array([embedding]).astype('float32'))
            
            # Store document and metadata
            self.documents.append(document)
            self.metadata.append(document.metadata)
        
        print(f"✅ Knowledge base now has {len(self.documents)} documents")
        
        # Save to disk
        self._save_to_disk()
    
    def search(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Search the knowledge base for relevant documents
        
        Args:
            query: Search query string
            top_k: Number of results to return
            filters: Optional filters on metadata
        
        Returns:
            List of search results with content and metadata
        """
        # Generate query embedding
        query_embedding = self._get_embedding(query)
        
        # Search in FAISS index
        distances, indices = self.index.search(
            np.array([query_embedding]).astype('float32'), 
            min(top_k * 2, len(self.documents))  # Search more then filter
        )
        
        # Collect results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                document = self.documents[idx]
                
                # Apply filters if provided
                if filters and not self._matches_filters(document.metadata, filters):
                    continue
                
                # Calculate similarity score (convert distance to similarity)
                similarity = 1.0 / (1.0 + distance)
                
                results.append({
                    "content": document.content,
                    "metadata": document.metadata,
                    "similarity_score": similarity,
                    "distance": distance
                })
                
                if len(results) >= top_k:
                    break
        
        # Sort by similarity score
        results.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        return results
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text, using cache if available"""
        # Simple hash for caching
        text_hash = hash(text) % (10 ** 8)
        
        if text_hash in self.embedding_cache:
            return self.embedding_cache[text_hash]
        
        # Generate new embedding
        embedding = self.embedding_model.encode(text)
        self.embedding_cache[text_hash] = embedding
        
        return embedding
    
    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches all filters"""
        for key, value in filters.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True
    
    def _save_to_disk(self):
        """Save knowledge base to disk"""
        if not os.path.exists(self.persist_directory):
            os.makedirs(self.persist_directory)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(self.persist_directory, "faiss_index.bin"))
        
        # Save documents and metadata
        save_data = {
            "documents": [
                {"content": doc.content, "metadata": doc.metadata, "embedding": doc.embedding.tolist() if doc.embedding is not None else None}
                for doc in self.documents
            ],
            "metadata": self.metadata
        }
        
        with open(os.path.join(self.persist_directory, "documents.pkl"), "wb") as f:
            pickle.dump(save_data, f)
        
        print(f"💾 Knowledge base saved to {self.persist_directory}")
    
    def _load_from_disk(self):
        """Load knowledge base from disk"""
        faiss_path = os.path.join(self.persist_directory, "faiss_index.bin")
        docs_path = os.path.join(self.persist_directory, "documents.pkl")
        
        if os.path.exists(faiss_path) and os.path.exists(docs_path):
            try:
                # Load FAISS index
                self.index = faiss.read_index(faiss_path)
                
                # Load documents
                with open(docs_path, "rb") as f:
                    loaded_data = pickle.load(f)
                
                # Reconstruct documents
                self.documents = []
                for doc_data in loaded_data.get("documents", []):
                    document = self.Document(
                        content=doc_data["content"],
                        metadata=doc_data["metadata"]
                    )
                    if doc_data["embedding"]:
                        document.embedding = np.array(doc_data["embedding"])
                    self.documents.append(document)
                
                self.metadata = loaded_data.get("metadata", [])
                
                print(f"📖 Loaded knowledge base with {len(self.documents)} documents")
                
            except Exception as e:
                print(f"⚠️  Error loading knowledge base: {e}")
                print("Starting with empty knowledge base...")
        else:
            print("📝 No existing knowledge base found. Starting fresh...")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        return {
            "total_documents": len(self.documents),
            "vector_dimension": self.vector_dimension,
            "index_size": self.index.ntotal if hasattr(self.index, 'ntotal') else 0,
            "metadata_fields": list(set(key for meta in self.metadata for key in meta.keys())),
            "categories": list(set(meta.get('category', 'unknown') for meta in self.metadata)),
            "last_updated": datetime.now().isoformat()
        }
    
    def clear(self):
        """Clear the knowledge base"""
        self.index = faiss.IndexFlatL2(self.vector_dimension)
        self.documents = []
        self.metadata = []
        self.embedding_cache = {}
        print("🗑️  Knowledge base cleared")

# Initialize with default medical knowledge
def initialize_default_knowledge_base():
    """Initialize knowledge base with default medical information"""
    
    default_documents = [
        {
            "content": "Hypertension Stage 1: BP 130-139/80-89. First-line: Thiazide diuretics, ACE inhibitors, ARBs, or CCBs. Monitor every 3-6 months.",
            "metadata": {"category": "cardiology", "condition": "hypertension", "type": "treatment_guideline", "urgency": "routine"}
        },
        {
            "content": "Type 2 Diabetes: HbA1c target <7%. First-line: Metformin 500mg BID. Add SGLT2 inhibitors or GLP-1 RAs if CVD or CKD present.",
            "metadata": {"category": "endocrinology", "condition": "diabetes", "type": "treatment_guideline", "urgency": "routine"}
        },
        {
            "content": "Community-Acquired Pneumonia: CURB-65 score for severity. Treatment: Amoxicillin 1g TID or Doxycycline 100mg BID for 5-7 days.",
            "metadata": {"category": "pulmonology", "condition": "pneumonia", "type": "treatment_guideline", "urgency": "urgent"}
        },
        {
            "content": "Asthma Exacerbation: Use SABA every 4-6 hours. Add oral corticosteroids if no improvement. Consider hospitalization if PEF <40%.",
            "metadata": {"category": "pulmonology", "condition": "asthma", "type": "emergency_protocol", "urgency": "emergency"}
        },
        {
            "content": "Warfarin interactions: Avoid NSAIDs, certain antibiotics. Monitor INR weekly. Target INR 2.0-3.0 for most indications.",
            "metadata": {"category": "hematology", "condition": "anticoagulation", "type": "medication_safety", "urgency": "high"}
        },
        {
            "content": "Myocardial Infarction: ECG shows ST elevation. Emergency treatment: Aspirin, nitroglycerin, morphine, PCI if available.",
            "metadata": {"category": "cardiology", "condition": "mi", "type": "emergency_protocol", "urgency": "emergency"}
        },
        {
            "content": "COPD exacerbation: Increase bronchodilator use. Add antibiotics if purulent sputum. Consider steroids for severe cases.",
            "metadata": {"category": "pulmonology", "condition": "copd", "type": "treatment_guideline", "urgency": "urgent"}
        },
        {
            "content": "Depression screening: PHQ-9 score ≥10 indicates depression. First-line: SSRIs (sertraline 50mg daily). Follow up in 2-4 weeks.",
            "metadata": {"category": "psychiatry", "condition": "depression", "type": "screening_guideline", "urgency": "routine"}
        },
        {
            "content": "Sepsis protocol: Early antibiotics within 1 hour, fluid resuscitation, source control. Monitor lactate and blood pressure.",
            "metadata": {"category": "critical_care", "condition": "sepsis", "type": "emergency_protocol", "urgency": "emergency"}
        },
        {
            "content": "Heart failure with reduced EF: Start ACE inhibitor + beta-blocker. Add SGLT2 inhibitor. Monitor weight daily.",
            "metadata": {"category": "cardiology", "condition": "heart_failure", "type": "treatment_guideline", "urgency": "urgent"}
        }
    ]
    
    kb = MedicalKnowledgeBase()
    kb.add_documents(default_documents)
    
    return kb

if __name__ == "__main__":
    # Test the knowledge base
    print("🧪 Testing Medical Knowledge Base...")
    
    kb = initialize_default_knowledge_base()
    
    # Test search
    query = "treatment for hypertension"
    results = kb.search(query, top_k=3)
    
    print(f"\n🔍 Search results for '{query}':")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['content'][:100]}...")
        print(f"   Category: {result['metadata'].get('category', 'N/A')}")
        print(f"   Similarity: {result['similarity_score']:.3f}")
    
    # Print statistics
    stats = kb.get_statistics()
    print(f"\n📊 Knowledge Base Statistics:")
    print(f"   Total Documents: {stats['total_documents']}")
    print(f"   Categories: {', '.join(stats['categories'])}")