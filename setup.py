"""
AmbedkarGPT Setup Script
Initializes the environment and downloads required models
"""

import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"   ✗ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    
    print(f"   ✓ Python {version.major}.{version.minor}.{version.micro}")
    return True


def create_directories():
    """Create necessary directories"""
    print("\nCreating directories...")
    
    directories = [
        "data/raw",
        "data/processed",
        "data/processed/graphs",
        "data/processed/embeddings",
        "logs"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"   ✓ {dir_path}")
    
    return True


def check_dependencies():
    """Check if dependencies are installed"""
    print("\nChecking dependencies...")
    
    try:
        import sentence_transformers
        print("   ✓ sentence-transformers")
    except ImportError:
        print("   ✗ sentence-transformers not found")
        return False
    
    try:
        import spacy
        print("   ✓ spacy")
    except ImportError:
        print("   ✗ spacy not found")
        return False
    
    try:
        import networkx
        print("   ✓ networkx")
    except ImportError:
        print("   ✗ networkx not found")
        return False
    
    try:
        import pypdf
        print("   ✓ pypdf")
    except ImportError:
        print("   ✗ pypdf not found")
        return False
    
    return True


def download_spacy_model():
    """Download spaCy model"""
    print("\nDownloading spaCy model...")
    
    try:
        import spacy
        
        # Check if model already exists
        try:
            spacy.load("en_core_web_sm")
            print("   ✓ en_core_web_sm already installed")
            return True
        except OSError:
            pass
        
        # Download model
        print("   Downloading en_core_web_sm...")
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
            check=True
        )
        print("   ✓ en_core_web_sm downloaded")
        return True
        
    except Exception as e:
        print(f"   ✗ Error downloading spaCy model: {e}")
        return False


def check_ollama():
    """Check if Ollama is available"""
    print("\nChecking Ollama (optional for LLM features)...")
    
    try:
        import ollama
        
        # Try to list models
        try:
            models = ollama.list()
            print("   ✓ Ollama is running")
            
            # Check for llama3
            model_names = [m['name'] for m in models.get('models', [])]
            if any('llama3' in name for name in model_names):
                print("   ✓ llama3 model found")
            else:
                print("   ⚠ llama3 model not found")
                print("   Run: ollama pull llama3:8b")
            
            return True
            
        except Exception:
            print("   ⚠ Ollama not running")
            print("   LLM features will be unavailable")
            print("   To use LLM features:")
            print("   1. Install Ollama from https://ollama.ai")
            print("   2. Run: ollama serve")
            print("   3. Run: ollama pull llama3:8b")
            return False
            
    except ImportError:
        print("   ⚠ ollama package not installed")
        print("   Run: pip install ollama")
        return False


def verify_data():
    """Verify data files exist"""
    print("\nVerifying data files...")
    
    pdf_path = Path("data/Ambedkar_book.pdf")
    if pdf_path.exists():
        print(f"   ✓ Found {pdf_path}")
        print(f"   Size: {pdf_path.stat().st_size / 1024:.1f} KB")
        return True
    else:
        print(f"   ⚠ PDF not found at {pdf_path}")
        print("   Please place your PDF file in the data/ directory")
        return False


def main():
    """Run setup"""
    print("="*60)
    print("AmbedkarGPT Setup")
    print("="*60)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Create directories
    if not create_directories():
        success = False
    
    # Check dependencies
    if not check_dependencies():
        print("\n⚠ Some dependencies are missing.")
        print("Install them with: pip install -r requirements.txt")
        success = False
    else:
        # Download spaCy model
        if not download_spacy_model():
            success = False
    
    # Check Ollama (optional)
    check_ollama()
    
    # Verify data
    verify_data()
    
    print("\n" + "="*60)
    if success:
        print("Setup Complete!")
        print("="*60)
        print("\nNext steps:")
        print("1. Run demo: python demo.py")
        print("2. Build pipeline: python main.py --mode build")
        print("3. Query system: python main.py --mode query --question 'Your question'")
    else:
        print("Setup Incomplete")
        print("="*60)
        print("\nPlease fix the errors above and run setup again.")
    
    print("="*60)


if __name__ == "__main__":
    main()
