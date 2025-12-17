"""
Entity extraction convenience function
"""

from .entity_extractor import EntityExtractor


def extract_entities(text: str, model_name: str = "en_core_web_sm"):
    """
    Extract entities from text
    
    Args:
        text: Input text
        model_name: spaCy model name
        
    Returns:
        List of entity dictionaries
    """
    extractor = EntityExtractor(model_name=model_name)
    return extractor.extract_entities(text)
