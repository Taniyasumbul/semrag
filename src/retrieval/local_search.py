"""
Local Graph Search for RAG
Implements entity-based and chunk-based retrieval
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from typing import List, Dict, Set
import numpy as np


class LocalGraphSearch:
    """Local search in knowledge graph"""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        tau_e: float = 0.7,
        tau_d: float = 0.6,
        top_k: int = 5
    ):
        """
        Initialize local graph search
        
        Args:
            model_name: Sentence transformer model
            tau_e: Entity similarity threshold
            tau_d: Chunk similarity threshold
            top_k: Number of results to return
        """
        print(f"Loading embedding model for retrieval: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.tau_e = tau_e
        self.tau_d = tau_d
        self.top_k = top_k
    
    def extract_query_entities(
        self,
        query: str,
        graph: nx.Graph
    ) -> List[str]:
        """Extract entities from query that exist in graph"""
        query_lower = query.lower()
        query_entities = []
        
        # Simple keyword matching with graph nodes
        for node in graph.nodes():
            if node.lower() in query_lower:
                query_entities.append(node)
        
        return query_entities
    
    def find_related_entities(
        self,
        query_entities: List[str],
        graph: nx.Graph,
        max_hops: int = 2
    ) -> Set[str]:
        """Find entities related to query entities in graph"""
        related = set(query_entities)
        
        for entity in query_entities:
            if entity in graph:
                # Get neighbors within max_hops
                for node in graph.nodes():
                    try:
                        path_length = nx.shortest_path_length(graph, entity, node)
                        if path_length <= max_hops:
                            related.add(node)
                    except nx.NetworkXNoPath:
                        continue
        
        return related
    
    def score_chunks_by_entities(
        self,
        chunks: List[Dict],
        related_entities: Set[str]
    ) -> Dict[int, float]:
        """Score chunks based on entity overlap"""
        scores = {}
        
        for chunk in chunks:
            chunk_entities = set()
            for entity in chunk.get('entities', []):
                chunk_entities.add(entity['text'].lower())
            
            # Calculate overlap score
            overlap = len(chunk_entities.intersection(related_entities))
            if overlap > 0:
                scores[chunk['id']] = overlap / len(related_entities) if related_entities else 0
        
        return scores
    
    def score_chunks_by_similarity(
        self,
        query: str,
        chunks: List[Dict]
    ) -> Dict[int, float]:
        """Score chunks based on semantic similarity"""
        query_emb = self.model.encode([query])[0]
        scores = {}
        
        for chunk in chunks:
            chunk_emb = self.model.encode([chunk['text']])[0]
            sim = cosine_similarity([query_emb], [chunk_emb])[0][0]
            
            if sim > self.tau_d:
                scores[chunk['id']] = float(sim)
        
        return scores
    
    def search(
        self,
        query: str,
        chunks: List[Dict],
        graph: nx.Graph
    ) -> List[Dict]:
        """
        Perform local graph search
        
        Args:
            query: Search query
            chunks: List of chunks
            graph: Knowledge graph
            
        Returns:
            List of retrieved chunks with scores
        """
        # Extract query entities
        query_entities = self.extract_query_entities(query, graph)
        
        # Find related entities
        related_entities = self.find_related_entities(query_entities, graph)
        
        # Score chunks by entities
        entity_scores = self.score_chunks_by_entities(chunks, related_entities)
        
        # Score chunks by similarity
        similarity_scores = self.score_chunks_by_similarity(query, chunks)
        
        # Combine scores (hybrid approach)
        combined_scores = {}
        all_chunk_ids = set(entity_scores.keys()) | set(similarity_scores.keys())
        
        for chunk_id in all_chunk_ids:
            e_score = entity_scores.get(chunk_id, 0)
            s_score = similarity_scores.get(chunk_id, 0)
            # Weighted combination
            combined_scores[chunk_id] = 0.5 * e_score + 0.5 * s_score
        
        # Sort by score and get top-k
        sorted_chunks = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:self.top_k]
        
        # Get chunk objects
        chunk_dict = {c['id']: c for c in chunks}
        results = []
        
        for chunk_id, score in sorted_chunks:
            results.append({
                'chunk': chunk_dict[chunk_id],
                'score': score,
                'entity_score': entity_scores.get(chunk_id, 0),
                'similarity_score': similarity_scores.get(chunk_id, 0)
            })
        
        return results


def local_graph_search(
    query: str,
    chunks: List[Dict],
    graph: nx.Graph,
    tau_e: float = 0.7,
    tau_d: float = 0.6,
    top_k: int = 5
) -> List[Dict]:
    """
    Convenience function for local graph search
    
    Args:
        query: Search query
        chunks: List of chunks
        graph: Knowledge graph
        tau_e: Entity similarity threshold
        tau_d: Chunk similarity threshold
        top_k: Number of results
        
    Returns:
        List of retrieved chunks
    """
    searcher = LocalGraphSearch(
        tau_e=tau_e,
        tau_d=tau_d,
        top_k=top_k
    )
    return searcher.search(query, chunks, graph)
