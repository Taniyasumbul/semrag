"""
Community Detection for Knowledge Graph
Implements Louvain and Leiden algorithms for hierarchical clustering
"""

import networkx as nx
from typing import Dict, List, Optional
import community as community_louvain


class CommunityDetector:
    """Detect communities in knowledge graph"""
    
    def __init__(self, algorithm: str = "louvain"):
        """
        Initialize community detector
        
        Args:
            algorithm: 'louvain' or 'leiden'
        """
        self.algorithm = algorithm.lower()
        
        if self.algorithm not in ['louvain', 'leiden']:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'louvain' or 'leiden'")
    
    def detect_louvain(self, graph: nx.Graph) -> Dict[str, int]:
        """Detect communities using Louvain algorithm"""
        return community_louvain.best_partition(graph)
    
    def detect_leiden(self, graph: nx.Graph) -> Dict[str, int]:
        """Detect communities using Leiden algorithm"""
        try:
            import leidenalg
            import igraph as ig
            
            # Convert NetworkX graph to igraph
            edge_list = list(graph.edges())
            node_list = list(graph.nodes())
            node_to_idx = {node: idx for idx, node in enumerate(node_list)}
            
            ig_edges = [(node_to_idx[e[0]], node_to_idx[e[1]]) for e in edge_list]
            ig_graph = ig.Graph(edges=ig_edges)
            
            # Run Leiden algorithm
            partition = leidenalg.find_partition(
                ig_graph,
                leidenalg.ModularityVertexPartition
            )
            
            # Convert back to node: community mapping
            communities = {}
            for node_idx, community_id in enumerate(partition.membership):
                communities[node_list[node_idx]] = community_id
            
            return communities
            
        except ImportError:
            print("Leiden algorithm requires leidenalg and igraph packages.")
            print("Falling back to Louvain algorithm.")
            return self.detect_louvain(graph)
    
    def detect(self, graph: nx.Graph) -> Dict[str, int]:
        """
        Detect communities in graph
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Dictionary mapping node to community ID
        """
        print(f"Detecting communities using {self.algorithm} algorithm...")
        
        if self.algorithm == 'louvain':
            communities = self.detect_louvain(graph)
        else:
            communities = self.detect_leiden(graph)
        
        num_communities = len(set(communities.values()))
        print(f"Found {num_communities} communities")
        
        return communities
    
    def get_community_stats(
        self,
        graph: nx.Graph,
        communities: Dict[str, int]
    ) -> Dict[int, Dict]:
        """Get statistics for each community"""
        stats = {}
        
        for node, comm_id in communities.items():
            if comm_id not in stats:
                stats[comm_id] = {
                    'nodes': [],
                    'size': 0,
                    'total_frequency': 0
                }
            
            stats[comm_id]['nodes'].append(node)
            stats[comm_id]['size'] += 1
            
            # Add node frequency if available
            if 'frequency' in graph.nodes[node]:
                stats[comm_id]['total_frequency'] += graph.nodes[node]['frequency']
        
        return stats


def detect_communities(
    graph: nx.Graph,
    algorithm: str = "louvain"
) -> Dict[str, int]:
    """
    Convenience function for community detection
    
    Args:
        graph: NetworkX graph
        algorithm: 'louvain' or 'leiden'
        
    Returns:
        Dictionary mapping node to community ID
    """
    detector = CommunityDetector(algorithm=algorithm)
    return detector.detect(graph)
