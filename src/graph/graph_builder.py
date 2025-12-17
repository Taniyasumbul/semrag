"""
Knowledge Graph Construction
Builds entity co-occurrence graph from chunks
"""

import networkx as nx
from typing import List, Dict, Set, Tuple
from collections import defaultdict


class GraphBuilder:
    """Build knowledge graph from entity-enriched chunks"""
    
    def __init__(
        self,
        min_entity_frequency: int = 2,
        edge_weight_threshold: int = 1
    ):
        """
        Initialize graph builder
        
        Args:
            min_entity_frequency: Minimum entity occurrences to include
            edge_weight_threshold: Minimum edge weight to include
        """
        self.min_entity_frequency = min_entity_frequency
        self.edge_weight_threshold = edge_weight_threshold
    
    def extract_entity_texts(self, chunks: List[Dict]) -> Dict[str, int]:
        """Extract all entities and their frequencies"""
        entity_freq = defaultdict(int)
        
        for chunk in chunks:
            entities = chunk.get('entities', [])
            seen_in_chunk = set()
            
            for entity in entities:
                entity_text = entity['text'].lower()
                if entity_text not in seen_in_chunk:
                    entity_freq[entity_text] += 1
                    seen_in_chunk.add(entity_text)
        
        return dict(entity_freq)
    
    def filter_entities(
        self,
        entity_freq: Dict[str, int]
    ) -> Set[str]:
        """Filter entities by minimum frequency"""
        return {
            entity for entity, freq in entity_freq.items()
            if freq >= self.min_entity_frequency
        }
    
    def build_co_occurrence_graph(
        self,
        chunks: List[Dict],
        valid_entities: Set[str]
    ) -> nx.Graph:
        """Build entity co-occurrence graph"""
        G = nx.Graph()
        edge_weights = defaultdict(int)
        
        # Add nodes with attributes
        entity_info = defaultdict(lambda: {
            'frequency': 0,
            'chunks': [],
            'labels': set()
        })
        
        for chunk in chunks:
            entities = chunk.get('entities', [])
            chunk_entities = []
            
            # Collect valid entities in this chunk
            for entity in entities:
                entity_text = entity['text'].lower()
                if entity_text in valid_entities:
                    chunk_entities.append(entity_text)
                    entity_info[entity_text]['frequency'] += 1
                    entity_info[entity_text]['chunks'].append(chunk['id'])
                    entity_info[entity_text]['labels'].add(entity['label'])
            
            # Create edges for co-occurring entities
            for i in range(len(chunk_entities)):
                for j in range(i + 1, len(chunk_entities)):
                    e1, e2 = sorted([chunk_entities[i], chunk_entities[j]])
                    edge_weights[(e1, e2)] += 1
        
        # Add nodes
        for entity, info in entity_info.items():
            G.add_node(
                entity,
                frequency=info['frequency'],
                chunks=info['chunks'],
                labels=list(info['labels'])
            )
        
        # Add edges with weights
        for (e1, e2), weight in edge_weights.items():
            if weight >= self.edge_weight_threshold:
                G.add_edge(e1, e2, weight=weight)
        
        return G
    
    def build(self, chunks: List[Dict]) -> nx.Graph:
        """
        Build complete knowledge graph
        
        Args:
            chunks: List of entity-enriched chunks
            
        Returns:
            NetworkX graph
        """
        print(f"Building knowledge graph from {len(chunks)} chunks...")
        
        # Extract and filter entities
        entity_freq = self.extract_entity_texts(chunks)
        print(f"Found {len(entity_freq)} unique entities")
        
        valid_entities = self.filter_entities(entity_freq)
        print(f"Filtered to {len(valid_entities)} entities (freq >= {self.min_entity_frequency})")
        
        # Build graph
        graph = self.build_co_occurrence_graph(chunks, valid_entities)
        
        print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        
        return graph


def build_graph(
    chunks: List[Dict],
    min_entity_frequency: int = 2,
    edge_weight_threshold: int = 1
) -> nx.Graph:
    """
    Convenience function to build knowledge graph
    
    Args:
        chunks: List of entity-enriched chunks
        min_entity_frequency: Minimum entity occurrences
        edge_weight_threshold: Minimum edge weight
        
    Returns:
        NetworkX graph
    """
    builder = GraphBuilder(
        min_entity_frequency=min_entity_frequency,
        edge_weight_threshold=edge_weight_threshold
    )
    return builder.build(chunks)
