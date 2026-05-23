"""
Knowledge Base Module

This module manages the Retrieval-Augmented Generation (RAG) vector database.
It parses raw biomechanics text files, chunks them, computes embeddings using 
SentenceTransformers, and stores them in a local ChromaDB instance. It also provides
a two-stage retrieval mechanism (Vector Search + CrossEncoder Reranking) for 
fetching highly relevant context.
"""
import os
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from biomechanics_knowledge import PASSAGES

class ExerciseKnowledgeBase:
    def __init__(self):
        """
        Initializes the embedding model, reranker, and ChromaDB client.
        Parses the biomechanics_knowledge.txt file to populate the database on first run.
        """
        # Initialize models
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('BAAI/bge-reranker-base')
        
        # Initialize ChromaDB
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chroma_db')
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="biomechanics_v2",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Populate on first run if empty
        if self.collection.count() == 0:
            print("Populating ChromaDB with biomechanics knowledge from txt...")
            self._populate_db()

    def _parse_txt(self):
        txt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'biomechanics_knowledge.txt')
        with open(txt_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        passages = []
        sections = content.split("---")
        for section in sections:
            section = section.strip()
            if not section or "EXERCISE BIOMECHANICS" in section:
                continue
                
            lines = section.split('\n')
            header = lines[0].strip()
            
            exercise = header.split("—")[0].strip().lower() if "—" in header else "unknown"
            
            joint = "unknown"
            header_upper = header.upper()
            if "KNEE" in header_upper: joint = "knee"
            elif "HIP" in header_upper or "LUMBAR" in header_upper or "BACK" in header_upper: joint = "hip"
            elif "ELBOW" in header_upper: joint = "elbow"
            
            passages.append({
                "text": section,
                "metadata": {"exercise": exercise, "joint": joint}
            })
            
        return passages

    def _populate_db(self):
        passages = self._parse_txt()
        documents = []
        metadatas = []
        ids = []
        
        for i, passage in enumerate(passages):
            documents.append(passage["text"])
            metadatas.append(passage["metadata"])
            ids.append(f"doc_{i}")
            
        # Embed and insert
        if documents:
            embeddings = self.embedding_model.encode(documents).tolist()
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )

    def retrieve(self, query: str, exercise: str, joint: str) -> list[str]:
        # Stage 1: Retrieval with metadata pre-filtering
        query_embedding = self.embedding_model.encode(query).tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=10,
            where={
                "$and": [
                    {"exercise": exercise},
                    {"joint": joint}
                ]
            }
        )
        
        # Handle cases where filter is too restrictive or no results
        if not results['documents'] or not results['documents'][0]:
            # Fallback without joint filter
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=10,
                where={"exercise": exercise}
            )
            
        if not results['documents'] or not results['documents'][0]:
            return []

        # Filter by cosine distance (Chroma returns distance, 1 - distance = similarity)
        # Cosine distance = 1 - Cosine similarity.
        # We want similarity > 0.45, so distance < 0.55
        candidates = []
        for doc, dist in zip(results['documents'][0], results['distances'][0]):
            if dist < 0.55: # meaning similarity > 0.45
                candidates.append(doc)
                
        if not candidates:
            return []

        # Stage 2: Reranking with CrossEncoder
        # CrossEncoder expects pairs of (query, document)
        pairs = [[query, doc] for doc in candidates]
        scores = self.reranker.predict(pairs)
        
        # Sort candidates by score descending
        scored_candidates = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        
        # Return top 3
        top_3 = [doc for doc, score in scored_candidates[:3]]
        return top_3
