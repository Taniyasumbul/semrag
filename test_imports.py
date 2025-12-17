#!/usr/bin/env python3
"""
Test script to verify all imports work correctly in the ambedkargpt project.
"""

import sys
import os

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test all module imports."""
    try:
        # Test chunking imports
        from src.chunking import semantic_chunk, buffer_merge
        print("✓ Chunking imports successful")

        # Test graph imports
        from src.graph import extract_entities, build_graph, detect_communities
        print("✓ Graph imports successful")

        # Test retrieval imports
        from src.retrieval import local_graph_search, global_graph_search
        print("✓ Retrieval imports successful")

        # Test LLM imports
        from src.llm import generate_answer
        print("✓ LLM imports successful")

        # Test pipeline imports
        from src.pipeline.ambedkargpt import load_pdf, semantic_chunk as pipeline_chunk
        print("✓ Pipeline imports successful")

        print("\n🎉 All imports successful! The ambedkargpt project is ready to use.")
        return True

    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
