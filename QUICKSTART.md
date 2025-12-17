# Quick Start Guide

## Fix the Import Error (EASY WAY)

### Automated Fix (Windows)

Simply run the fix script:

```bash
fix_dependencies.bat
```

This will automatically:
1. Uninstall conflicting packages
2. Reinstall everything in the correct order
3. Download the spaCy model
4. Test the installation

### Manual Fix (if script doesn't work)

```bash
# 1. Uninstall conflicting packages
pip uninstall transformers sentence-transformers torch -y

# 2. Reinstall in correct order
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
pip install sentence-transformers

# 3. Install other dependencies
pip install spacy networkx python-louvain scikit-learn pypdf numpy pyyaml

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Test it works
python test_imports.py
```

## Test the Installation

```bash
python test_imports.py
```

Expected output:
```
✓ Chunking imports successful
✓ Graph imports successful
✓ Retrieval imports successful
✓ LLM imports successful
✓ Pipeline imports successful

🎉 All imports successful! The ambedkargpt project is ready to use.
```

## Run the Demo

```bash
python demo.py
```

## Next Steps

1. **Build the pipeline**:
   ```bash
   python main.py --mode build
   ```

2. **Query the system**:
   ```bash
   python main.py --mode query --question "What did Ambedkar say about caste?"
   ```

3. **Interactive mode**:
   ```bash
   python main.py --mode interactive
   ```

## Note on Optional Dependencies

- **Ollama**: Only needed for LLM answer generation. The system works without it.
- **langchain, chromadb, faiss**: Not required for basic functionality
- **leidenalg, igraph**: Only needed if you want to use Leiden algorithm instead of Louvain

The minimal requirements file includes only what's essential to run the core system.

