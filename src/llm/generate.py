"""
LLM Answer Generation
Simple wrapper for generating answers
"""

from .answer_generator import AnswerGenerator


def generate_answer(query: str, local_context, global_context, model_name: str = "llama3:8b"):
    """
    Generate answer using LLM
    
    Args:
        query: User question
        local_context: Local search results
        global_context: Global search results
        model_name: LLM model name
        
    Returns:
        Generated answer string
    """
    generator = AnswerGenerator(model_name=model_name)
    return generator.generate_answer(query, local_context, global_context)
