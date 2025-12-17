"""
Semantic Chunking using Sentence Embeddings
Implements the semantic chunking algorithm from the paper
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict
import re


class SemanticChunker:
    """Semantic chunking based on cosine similarity between sentences"""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.5,
        max_tokens: int = 1024
    ):
        """
        Initialize semantic chunker
        
        Args:
            model_name: Sentence transformer model name
            threshold: Cosine distance threshold (τ)
            max_tokens: Maximum tokens per chunk
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
        self.max_tokens = max_tokens
    
    def split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        # Clean up
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    
    def calculate_distances(self, embeddings: np.ndarray) -> List[float]:
        """Calculate cosine distances between consecutive sentences"""
        distances = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
            distance = 1 - sim  # Convert similarity to distance
            distances.append(distance)
        return distances
    
    def chunk_by_threshold(
        self,
        sentences: List[str],
        distances: List[float]
    ) -> List[List[str]]:
        """Group sentences into chunks based on distance threshold"""
        chunks = []
        current_chunk = [sentences[0]]
        
        for i, distance in enumerate(distances):
            if distance > self.threshold:
                # Start new chunk
                chunks.append(current_chunk)
                current_chunk = [sentences[i + 1]]
            else:
                # Add to current chunk
                current_chunk.append(sentences[i + 1])
        
        # Add last chunk
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def split_long_chunks(self, chunks: List[List[str]]) -> List[List[str]]:
        """Split chunks that exceed max_tokens"""
        result = []
        
        for chunk in chunks:
            chunk_text = ' '.join(chunk)
            # Rough token count (words * 1.3)
            token_count = len(chunk_text.split()) * 1.3
            
            if token_count <= self.max_tokens:
                result.append(chunk)
            else:
                # Split into smaller sub-chunks
                sub_chunk = []
                for sentence in chunk:
                    sub_chunk.append(sentence)
                    sub_text = ' '.join(sub_chunk)
                    sub_tokens = len(sub_text.split()) * 1.3
                    
                    if sub_tokens >= self.max_tokens:
                        result.append(sub_chunk)
                        sub_chunk = []
                
                if sub_chunk:
                    result.append(sub_chunk)
        
        return result
    
    def chunk(self, text: str) -> List[Dict]:
        """
        Perform semantic chunking on text
        
        Args:
            text: Input text
            
        Returns:
            List of chunk dictionaries
        """
        # Split into sentences
        sentences = self.split_sentences(text)
        
        if len(sentences) == 0:
            return []
        
        if len(sentences) == 1:
            return [{'text': sentences[0], 'sentences': sentences}]
        
        # Generate embeddings
        print(f"Generating embeddings for {len(sentences)} sentences...")
        embeddings = self.model.encode(sentences)
        
        # Calculate distances
        distances = self.calculate_distances(embeddings)
        
        # Chunk by threshold
        chunks = self.chunk_by_threshold(sentences, distances)
        
        # Split long chunks
        chunks = self.split_long_chunks(chunks)
        
        # Convert to dictionaries
        result = []
        for i, chunk in enumerate(chunks):
            result.append({
                'id': i,
                'text': ' '.join(chunk),
                'sentences': chunk,
                'sentence_count': len(chunk)
            })
        
        print(f"Created {len(result)} semantic chunks")
        return result


def semantic_chunk(
    text: str,
    threshold: float = 0.5,
    max_tokens: int = 1024
) -> List[Dict]:
    """
    Convenience function for semantic chunking
    
    Args:
        text: Input text
        threshold: Cosine distance threshold
        max_tokens: Maximum tokens per chunk
        
    Returns:
        List of chunk dictionaries
    """
    chunker = SemanticChunker(
        threshold=threshold,
        max_tokens=max_tokens
    )
    return chunker.chunk(text)

