# src/llm/answer_generator.py
from typing import List, Dict

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

class AnswerGenerator:
    """Generate answers using LLM with retrieved context"""
    
    def __init__(self, model_name="phi3:mini"):

        self.model_name = model_name
        
    def generate_answer(
        self,
        query: str,
        local_context: List[Dict],
        global_context: List[Dict]
    ) -> str:
        """Generate final answer using local and global context"""
        
        # Build context from local search
        local_texts = [item['chunk']['text'] for item in local_context]
        
        # Build context from global search
        global_texts = [item['summary'] for item in global_context]
        
        # Create prompt
        prompt = self._create_prompt(query, local_texts, global_texts)
        
        # Check if Ollama is available
        if not OLLAMA_AVAILABLE:
            return "LLM unavailable (ollama not installed). Install with: pip install ollama"
        
        # Generate answer
        try:
            response = ollama.generate(
            model="phi3:mini",
            prompt=prompt,
            options={
           "num_ctx": 1024,
           "num_predict": 256 
    }
)
            return response['response']
        except Exception as e:
            return f"LLM unavailable: {str(e)}"
    
    def _create_prompt(
        self,
        query: str,
        local_texts: List[str],
        global_texts: List[str]
    ) -> str:
        """Create prompt for LLM"""
        prompt = f"""
Based on the following context about Dr. B.R. Ambedkar's work, answer the question.

Relevant Passages:
{self._format_context(local_texts)}

High-Level Summaries:
{self._format_context(global_texts)}

Question: {query}

Provide a comprehensive answer based on the context. If the context doesn't contain enough information, say so clearly.

Answer:"""
        
        return prompt
    
    def _format_context(self, texts: List[str]) -> str:
        """Format context texts"""
        formatted = []
        for i, text in enumerate(texts, 1):
            formatted.append(f"{i}. {text[:120]}...")
        return '\n\n'.join(formatted)