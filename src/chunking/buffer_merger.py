"""
Buffer Merging for Semantic Chunks
Merges adjacent chunks to provide better context
"""

from typing import List, Dict


def buffer_merge(chunks: List[Dict], buffer_size: int = 1) -> List[Dict]:
    """
    Merge adjacent chunks with buffer for better context
    
    Args:
        chunks: List of chunk dictionaries
        buffer_size: Number of adjacent chunks to merge (b)
        
    Returns:
        List of merged chunk dictionaries
    """
    if not chunks:
        return []
    
    merged_chunks = []
    
    for i, chunk in enumerate(chunks):
        # Get indices of chunks to merge
        start_idx = max(0, i - buffer_size)
        end_idx = min(len(chunks), i + buffer_size + 1)
        
        # Merge texts from adjacent chunks
        merged_text = ' '.join([
            chunks[j]['text'] for j in range(start_idx, end_idx)
        ])
        
        # Create merged chunk
        merged_chunk = {
            'id': chunk['id'],
            'text': merged_text,
            'original_text': chunk['text'],
            'buffer_range': (start_idx, end_idx),
            'entities': chunk.get('entities', []),
            'relationships': chunk.get('relationships', [])
        }
        
        merged_chunks.append(merged_chunk)
    
    return merged_chunks


def buffer_merge_simple(sentences: List[str], buffer_size: int = 1) -> List[str]:
    """
    Simple buffer merge for list of sentences
    
    Args:
        sentences: List of sentences
        buffer_size: Number of adjacent sentences to include
        
    Returns:
        List of merged sentences
    """
    merged = []
    for i in range(len(sentences)):
        start = max(0, i - buffer_size)
        end = min(len(sentences), i + buffer_size + 1)
        merged.append(" ".join(sentences[start:end]))
    return merged
