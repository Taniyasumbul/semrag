"""
AmbedkarGPT Demo Script
Quick demonstration of the system's capabilities
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import DataLoader
from src.chunking import semantic_chunk


def main():
    """Run a simple demo"""
    print("="*60)
    print("AmbedkarGPT - Quick Demo")
    print("="*60)
    
    print("\n1. Testing Data Loader...")
    try:
        loader = DataLoader(data_path="data/")
        
        # Check if PDF exists
        pdf_path = Path("data/Ambedkar_book.pdf")
        if not pdf_path.exists():
            print(f"   Warning: PDF not found at {pdf_path}")
            print("   Using sample text instead...")
            
            sample_text = """
            Dr. B.R. Ambedkar was a jurist, economist, politician and social reformer.
            He inspired the Dalit Buddhist movement and campaigned against social discrimination.
            Ambedkar was independent India's first law minister and principal architect of the Constitution of India.
            He fought for the rights of the untouchables and worked to eradicate the caste system.
            His work on the annihilation of caste remains influential to this day.
            """
        else:
            print(f"   ✓ PDF found at {pdf_path}")
            print("   Loading first 1000 characters...")
            with open(pdf_path, 'rb') as f:
                import pypdf
                reader = pypdf.PdfReader(f)
                sample_text = reader.pages[0].extract_text()[:1000]
        
        print(f"   ✓ Loaded {len(sample_text)} characters")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    print("\n2. Testing Semantic Chunking...")
    try:
        chunks = semantic_chunk(sample_text, threshold=0.5, max_tokens=512)
        print(f"   ✓ Created {len(chunks)} semantic chunks")
        
        if chunks:
            print(f"\n   Sample chunk:")
            print(f"   {chunks[0]['text'][:200]}...")
            
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    print("\n3. Testing Entity Extraction...")
    try:
        from src.graph.entity_extractor import EntityExtractor
        
        extractor = EntityExtractor()
        
        if chunks:
            enriched = extractor.process_chunk(chunks[0])
            entities = enriched.get('entities', [])
            
            print(f"   ✓ Extracted {len(entities)} entities")
            
            if entities:
                print(f"\n   Sample entities:")
                for ent in entities[:5]:
                    print(f"   - {ent['text']} ({ent['label']})")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        print(f"   Note: Make sure spaCy model is installed:")
        print(f"   python -m spacy download en_core_web_sm")
        return
    
    print("\n4. Testing Graph Construction...")
    try:
        from src.graph import build_graph
        
        # Enrich all chunks
        enriched_chunks = []
        for chunk in chunks[:5]:  # Limit to 5 for demo
            enriched_chunks.append(extractor.process_chunk(chunk))
        
        graph = build_graph(enriched_chunks, min_entity_frequency=1)
        print(f"   ✓ Built graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Build the full pipeline:")
    print("   python main.py --mode build")
    print("\n2. Query the system:")
    print("   python main.py --mode query --question 'What did Ambedkar say about caste?'")
    print("\n3. Interactive mode:")
    print("   python main.py --mode interactive")
    print("="*60)


if __name__ == "__main__":
    main()
