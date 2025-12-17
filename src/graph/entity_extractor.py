"""
Entity Extraction for Knowledge Graph Construction
Uses spaCy for NER and dependency parsing
"""

import spacy
from typing import List, Dict, Tuple, Set
from collections import defaultdict
import re


class EntityExtractor:
    """Extract entities and relationships from text chunks"""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize entity extractor
        
        Args:
            model_name: spaCy model name
        """
        print(f"Loading spaCy model: {model_name}")
        self.nlp = spacy.load(model_name)
        
        # Add custom patterns for important entities
        self.custom_patterns = self._get_custom_patterns()
        
    def _get_custom_patterns(self) -> List[Dict]:
        """Define custom entity patterns for Ambedkar's work"""
        return [
            {"label": "CASTE", "pattern": "Brahmin"},
            {"label": "CASTE", "pattern": "Kshatriya"},
            {"label": "CASTE", "pattern": "Vaishya"},
            {"label": "CASTE", "pattern": "Shudra"},
            {"label": "CASTE", "pattern": "untouchable"},
            {"label": "CONCEPT", "pattern": "Chaturvarnya"},
            {"label": "CONCEPT", "pattern": "Varna"},
            {"label": "CONCEPT", "pattern": "caste system"},
            {"label": "CONCEPT", "pattern": "endogamy"},
            {"label": "CONCEPT", "pattern": "exogamy"},
        ]
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text
        
        Args:
            text: Input text
            
        Returns:
            List of entity dictionaries
        """
        doc = self.nlp(text)
        
        entities = []
        seen = set()
        
        # Extract spaCy entities
        for ent in doc.ents:
            if ent.text.lower() not in seen:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
                seen.add(ent.text.lower())
        
        # Extract custom patterns
        for pattern in self.custom_patterns:
            pattern_text = pattern['pattern']
            if pattern_text.lower() in text.lower():
                if pattern_text.lower() not in seen:
                    entities.append({
                        'text': pattern_text,
                        'label': pattern['label'],
                        'start': -1,
                        'end': -1
                    })
                    seen.add(pattern_text.lower())
        
        return entities
    
    def extract_relationships(self, text: str) -> List[Dict]:
        """
        Extract relationships between entities using dependency parsing
        
        Args:
            text: Input text
            
        Returns:
            List of relationship dictionaries
        """
        doc = self.nlp(text)
        
        relationships = []
        
        # Extract relationships based on dependency patterns
        for token in doc:
            # Subject-Verb-Object pattern
            if token.dep_ in ('nsubj', 'nsubjpass'):
                subject = token.text
                verb = token.head.text
                
                # Find objects
                for child in token.head.children:
                    if child.dep_ in ('dobj', 'attr', 'prep'):
                        obj = child.text
                        if child.dep_ == 'prep':
                            # Get the object of preposition
                            for prep_child in child.children:
                                if prep_child.dep_ == 'pobj':
                                    obj = prep_child.text
                        
                        relationships.append({
                            'subject': subject,
                            'predicate': verb,
                            'object': obj,
                            'type': 'SVO'
                        })
        
        # Extract copula relationships (X is Y)
        for token in doc:
            if token.dep_ == 'attr' and token.head.lemma_ == 'be':
                subject_tokens = [t for t in token.head.children if t.dep_ == 'nsubj']
                if subject_tokens:
                    relationships.append({
                        'subject': subject_tokens[0].text,
                        'predicate': 'is',
                        'object': token.text,
                        'type': 'COPULA'
                    })
        
        return relationships
    
    def extract_noun_chunks(self, text: str) -> List[str]:
        """
        Extract noun phrases/chunks
        
        Args:
            text: Input text
            
        Returns:
            List of noun chunks
        """
        doc = self.nlp(text)
        return [chunk.text for chunk in doc.noun_chunks]
    
    def process_chunk(self, chunk: Dict) -> Dict:
        """
        Process a single chunk to extract all information
        
        Args:
            chunk: Chunk dictionary with 'text' field
            
        Returns:
            Enriched chunk with entities and relationships
        """
        text = chunk['text']
        
        chunk['entities'] = self.extract_entities(text)
        chunk['relationships'] = self.extract_relationships(text)
        chunk['noun_chunks'] = self.extract_noun_chunks(text)
        
        return chunk
    
    def process_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Process multiple chunks
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            List of enriched chunks
        """
        print(f"Processing {len(chunks)} chunks for entity extraction...")
        
        enriched_chunks = []
        for chunk in chunks:
            enriched_chunk = self.process_chunk(chunk)
            enriched_chunks.append(enriched_chunk)
        
        return enriched_chunks
    
    def get_entity_frequency(self, chunks: List[Dict]) -> Dict[str, int]:
        """
        Get frequency of entities across all chunks
        
        Args:
            chunks: List of enriched chunks
            
        Returns:
            Dictionary mapping entity text to frequency
        """
        freq = defaultdict(int)
        
        for chunk in chunks:
            for entity in chunk.get('entities', []):
                freq[entity['text']] += 1
        
        return dict(freq)


def main():
    """Example usage"""
    extractor = EntityExtractor()
    
    sample_text = """
    Dr. B.R. Ambedkar fought against the caste system in India.
    The Brahmin class held superiority over the Shudra class.
    Hinduism was criticized by Ambedkar for perpetuating untouchability.
    """
    
    entities = extractor.extract_entities(sample_text)
    print("\nEntities:")
    for ent in entities:
        print(f"  {ent['text']} ({ent['label']})")
    
    relationships = extractor.extract_relationships(sample_text)
    print("\nRelationships:")
    for rel in relationships:
        print(f"  {rel['subject']} -> {rel['predicate']} -> {rel['object']}")


if __name__ == "__main__":
    main()
