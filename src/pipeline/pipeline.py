"""
Complete AmbedkarGPT Pipeline
Orchestrates the entire RAG system from data loading to answer generation
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional
import pickle

from data_loader import DataLoader
from src.chunking import semantic_chunk, buffer_merge
from src.graph import build_graph, detect_communities
from src.graph.entity_extractor import EntityExtractor
from src.graph.summarizer import CommunitySummarizer
from src.retrieval import local_graph_search, global_graph_search
from src.llm.answer_generator import AnswerGenerator


class AmbedkarGPTPipeline:
    """Complete RAG pipeline"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize pipeline with configuration
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_loader = None
        self.entity_extractor = None
        self.answer_generator = None
        self.community_summarizer = None
        
        # Data storage
        self.chunks = []
        self.graph = None
        self.communities = None
        self.community_summaries = []
        
    def load_and_process_data(self, pdf_filename: str = "Ambedkar_book.pdf"):
        """Load and preprocess PDF data"""
        print("\n=== Step 1: Loading and Processing Data ===")
        
        self.data_loader = DataLoader(
            data_path=self.config['paths']['raw_data']
        )
        
        # Load and clean text
        text = self.data_loader.load_and_preprocess(pdf_filename)
        
        # Save processed text
        processed_path = Path(self.config['paths']['processed_data'])
        processed_path.mkdir(parents=True, exist_ok=True)
        self.data_loader.save_text(text, "ambedkar_cleaned.txt")
        
        return text
    
    def create_chunks(self, text: str):
        """Create semantic chunks from text"""
        print("\n=== Step 2: Creating Semantic Chunks ===")
        
        # Semantic chunking
        chunks = semantic_chunk(
            text,
            threshold=self.config['chunking']['threshold'],
            max_tokens=self.config['chunking']['max_tokens']
        )
        
        # Buffer merging
        chunks = buffer_merge(
            chunks,
            buffer_size=self.config['chunking']['buffer_size']
        )
        
        self.chunks = chunks
        return chunks
    
    def extract_entities_from_chunks(self):
        """Extract entities from all chunks"""
        print("\n=== Step 3: Extracting Entities ===")
        
        self.entity_extractor = EntityExtractor(
            model_name=self.config['models']['spacy_model']
        )
        
        # Process chunks
        enriched_chunks = []
        for chunk in self.chunks:
            enriched_chunk = self.entity_extractor.process_chunk(chunk)
            enriched_chunks.append(enriched_chunk)
        
        self.chunks = enriched_chunks
        return enriched_chunks
    
    def build_knowledge_graph(self):
        """Build knowledge graph from entities"""
        print("\n=== Step 4: Building Knowledge Graph ===")
        
        self.graph = build_graph(
            self.chunks,
            min_entity_frequency=self.config['graph']['min_entity_frequency'],
            edge_weight_threshold=self.config['graph']['edge_weight_threshold']
        )
        
        return self.graph
    
    def detect_communities_in_graph(self):
        """Detect communities in knowledge graph"""
        print("\n=== Step 5: Detecting Communities ===")
        
        self.communities = detect_communities(
            self.graph,
            algorithm=self.config['graph']['community_algorithm']
        )
        
        return self.communities
    
    def generate_community_summaries(self):
        """Generate summaries for each community"""
        print("\n=== Step 6: Generating Community Summaries ===")
        
        self.community_summarizer = CommunitySummarizer(
            model_name=self.config['models']['llm_model']
        )
        
        # Group chunks by community
        community_chunks = {}
        for chunk in self.chunks:
            for entity in chunk.get('entities', []):
                entity_text = entity['text'].lower()
                if entity_text in self.communities:
                    comm_id = self.communities[entity_text]
                    if comm_id not in community_chunks:
                        community_chunks[comm_id] = []
                    community_chunks[comm_id].append(chunk)
        
        # Generate summaries
        summaries = []
        for comm_id, chunks in community_chunks.items():
            # Get community entities
            comm_entities = [
                e for e, c in self.communities.items() if c == comm_id
            ]
            
            # Get chunk texts
            chunk_texts = [c['text'] for c in chunks[:5]]  # Limit to 5 chunks
            
            # Generate summary
            try:
                summary = self.community_summarizer.summarize_community(
                    comm_entities,
                    [],  # relationships
                    chunk_texts
                )
                
                summaries.append({
                    'community_id': comm_id,
                    'entities': comm_entities,
                    'summary': summary,
                    'chunk_count': len(chunks)
                })
            except Exception as e:
                print(f"Warning: Could not generate summary for community {comm_id}: {e}")
                summaries.append({
                    'community_id': comm_id,
                    'entities': comm_entities,
                    'summary': f"Community about: {', '.join(comm_entities[:5])}",
                    'chunk_count': len(chunks)
                })
        
        self.community_summaries = summaries
        return summaries
    
    def query(self, question: str) -> Dict:
        """
        Query the RAG system
        
        Args:
            question: User question
            
        Returns:
            Dictionary with answer and context
        """
        print(f"\n=== Querying: {question} ===")
        
        # Local search
        print("Performing local graph search...")
        local_results = local_graph_search(
            question,
            self.chunks,
            self.graph,
            tau_e=self.config['retrieval']['local_search']['tau_e'],
            tau_d=self.config['retrieval']['local_search']['tau_d'],
            top_k=self.config['retrieval']['local_search']['top_k']
        )
        
        # Global search
        print("Performing global graph search...")
        global_results = global_graph_search(
            question,
            self.community_summaries,
            top_k=self.config['retrieval']['global_search']['top_k']
        )
        
        # Generate answer
        print("Generating answer...")
        if not self.answer_generator:
            self.answer_generator = AnswerGenerator(
                model_name=self.config['models']['llm_model']
            )
        
        try:
            answer = self.answer_generator.generate_answer(
                question,
                local_results,
                global_results
            )
        except Exception as e:
            print(f"Warning: Could not generate answer with LLM: {e}")
            print("Returning context only.")
            answer = "LLM unavailable. Please check Ollama is running."
        
        return {
            'question': question,
            'answer': answer,
            'local_context': local_results,
            'global_context': global_results
        }
    
    def save_pipeline(self, output_path: str = "data/processed/pipeline.pkl"):
        """Save pipeline state"""
        print(f"\nSaving pipeline to {output_path}...")
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'chunks': self.chunks,
            'graph': self.graph,
            'communities': self.communities,
            'community_summaries': self.community_summaries,
            'config': self.config
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(state, f)
        
        print("Pipeline saved successfully!")
    
    def load_pipeline(self, input_path: str = "data/processed/pipeline.pkl"):
        """Load pipeline state"""
        print(f"\nLoading pipeline from {input_path}...")
        
        with open(input_path, 'rb') as f:
            state = pickle.load(f)
        
        self.chunks = state['chunks']
        self.graph = state['graph']
        self.communities = state['communities']
        self.community_summaries = state['community_summaries']
        self.config = state.get('config', self.config)
        
        print("Pipeline loaded successfully!")
    
    def build_full_pipeline(self, pdf_filename: str = "Ambedkar_book.pdf"):
        """Run the complete pipeline from start to finish"""
        print("\n" + "="*60)
        print("AMBEDKARGPT - Building Complete Pipeline")
        print("="*60)
        
        # Load data
        text = self.load_and_process_data(pdf_filename)
        
        # Create chunks
        self.create_chunks(text)
        
        # Extract entities
        self.extract_entities_from_chunks()
        
        # Build graph
        self.build_knowledge_graph()
        
        # Detect communities
        self.detect_communities_in_graph()
        
        # Generate summaries (optional, requires Ollama)
        try:
            self.generate_community_summaries()
        except Exception as e:
            print(f"Warning: Could not generate community summaries: {e}")
            print("Continuing without summaries...")
        
        # Save pipeline
        self.save_pipeline()
        
        print("\n" + "="*60)
        print("Pipeline build complete!")
        print("="*60)
