"""
Global Graph Search for RAG
Retrieves community summaries for high-level context
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from typing import List, Dict
import numpy as np


class GlobalGraphSearch:
    """Global search using community summaries"""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        top_k: int = 3
    ):
        """
        Initialize global graph search
        
        Args:
            model_name: Sentence transformer model
            top_k: Number of communities to retrieve
        """
        self.model = SentenceTransformer(model_name)
        self.top_k = top_k
    
    def rank_communities(
        self,
        query: str,
        community_summaries: List[Dict]
    ) -> List[Dict]:
        """
        Rank communities by relevance to query
        
        Args:
            query: Search query
            community_summaries: List of community summary dicts
            
        Returns:
            Ranked list of community summaries
        """
        if not community_summaries:
            return []
        
        # Encode query
        query_emb = self.model.encode([query])[0]
        
        # Score each community
        scored_communities = []
        
        for comm in community_summaries:
            summary_text = comm.get('summary', '')
            if not summary_text:
                continue
            
            # Encode summary
            summary_emb = self.model.encode([summary_text])[0]
            
            # Calculate similarity
            sim = cosine_similarity([query_emb], [summary_emb])[0][0]
            
            scored_communities.append({
                **comm,
                'relevance_score': float(sim)
            })
        
        # Sort by relevance
        scored_communities.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return scored_communities[:self.top_k]
    
    def search(
        self,
        query: str,
        community_summaries: List[Dict]
    ) -> List[Dict]:
        """
        Perform global graph search
        
        Args:
            query: Search query
            community_summaries: List of community summaries
            
        Returns:
            Top-k relevant community summaries
        """
        return self.rank_communities(query, community_summaries)


def global_graph_search(
    query: str,
    community_summaries: List[Dict],
    top_k: int = 3
) -> List[Dict]:
    """
    Convenience function for global graph search
    
    Args:
        query: Search query
        community_summaries: List of community summary dicts
        top_k: Number of communities to retrieve
        
    Returns:
        Top-k relevant communities
    """
    searcher = GlobalGraphSearch(top_k=top_k)
    return searcher.search(query, community_summaries)
