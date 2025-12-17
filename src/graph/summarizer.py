# src/graph/summarizer.py
from typing import Dict, List

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

class CommunitySummarizer:
    """Generate summaries for graph communities"""
    
    def __init__(self, model_name="llama3:8b"):
        self.model_name = model_name
        
    def summarize_community(
        self,
        community_entities: List[str],
        community_relationships: List[Dict],
        chunks: List[str]
    ) -> str:
        """Generate summary for a community - Equation 3 from paper"""
        
        # Create prompt
        prompt = f"""
        Summarize the following information about a community of related concepts:
        
        Key Entities: {', '.join(community_entities)}
        
        Related Text Chunks:
        {' '.join(chunks[:3])}  # Limit to top 3 chunks
        
        Key Relationships:
        {self._format_relationships(community_relationships[:5])}
        
        Provide a concise 2-3 sentence summary of this community's main theme.
        """
        
        # Check if Ollama is available
        if not OLLAMA_AVAILABLE:
            return f"Community summary (LLM unavailable): {', '.join(community_entities[:5])}"
        
        # Call LLM
        try:
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt
            )
            return response['response']
        except Exception as e:
            return f"Community about: {', '.join(community_entities[:5])}"
    
    def _format_relationships(self, relationships: List[Dict]) -> str:
        """Format relationships for prompt"""
        formatted = []
        for rel in relationships:
            formatted.append(
                f"- {rel['subject']} {rel['predicate']} {rel['object']}"
            )
        return '\n'.join(formatted)