# AmbedkarGPT 🧠

A knowledge graph-based Retrieval-Augmented Generation (RAG) system for querying Dr. B.R. Ambedkar's writings. This system implements semantic chunking, entity extraction, community detection, and intelligent retrieval to provide contextually accurate answers.

## 🌟 Features

- **Semantic Chunking**: Intelligent text segmentation using cosine similarity
- **Knowledge Graph Construction**: Entity extraction and relationship mapping
- **Community Detection**: Hierarchical clustering using Louvain/Leiden algorithms
- **Hybrid Retrieval**: Local and global graph search strategies
- **LLM Integration**: Powered by Ollama for answer generation

## 📋 Prerequisites

- Python 3.8 or higher
- Ollama (for LLM integration)
- 4GB+ RAM recommended

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Activate virtual environment (if not already activated)
venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Run Setup

```bash
python setup.py
```

This will:
- Create necessary directories
- Verify dependencies
- Download required models
- Initialize configuration

### 3. Run Demo

```bash
python demo.py
```

This runs a simple demonstration showing:
- PDF loading
- Text preprocessing
- Semantic chunking
- Sample output

### 4. Run Full Pipeline

```bash
# Process documents and build knowledge graph
python main.py --mode build

# Query the system
python main.py --mode query --question "What did Ambedkar say about caste?"

# Interactive mode
python main.py --mode interactive
```

## 📁 Project Structure

```
ambedkargpt/
├── data/
│   ├── Ambedkar_book.pdf          # Source document
│   └── processed/                  # Processed data
├── src/
│   ├── chunking/                   # Semantic chunking modules
│   ├── graph/                      # Knowledge graph construction
│   ├── retrieval/                  # Search strategies
│   ├── llm/                        # LLM integration
│   └── pipeline/                   # End-to-end pipeline
├── test/                           # Test files
├── config.yaml                     # Configuration file
├── requirements.txt                # Python dependencies
├── main.py                         # Main entry point
├── demo.py                         # Quick demo script
├── setup.py                        # Setup script
└── README.md                       # This file
```

## ⚙️ Configuration

Edit `config.yaml` to customize:

- **Models**: Embedding model, spaCy model, LLM model
- **Chunking**: Threshold, buffer size, max tokens
- **Graph**: Community detection algorithm, thresholds
- **Retrieval**: Similarity thresholds, top-k results
- **Generation**: Temperature, max tokens, context window

## 🔧 Usage Examples

### Process a Document

```python
from data_loader import DataLoader

loader = DataLoader()
text = loader.load_and_preprocess("Ambedkar_book.pdf")
loader.save_text(text, "ambedkar_cleaned.txt")
```

### Semantic Chunking

```python
from src.chunking import semantic_chunk

chunks = semantic_chunk(text)
print(f"Created {len(chunks)} chunks")
```

### Test Imports

```bash
python test_imports.py
```

## 📊 Pipeline Stages

1. **Data Loading**: Extract and clean text from PDF
2. **Chunking**: Semantic segmentation with buffer merging
3. **Entity Extraction**: NER using spaCy
4. **Graph Construction**: Build entity co-occurrence graph
5. **Community Detection**: Identify topic clusters
6. **Indexing**: Create embeddings and vector store
7. **Retrieval**: Local/global graph search
8. **Generation**: LLM-based answer synthesis

## 🧪 Testing

```bash
# Test all imports
python test_imports.py

# Run unit tests
python -m pytest test/

# Test specific module
python test/test_chunking.py
```

## 🛠️ Development

### Adding New Features

1. Create module in appropriate `src/` subdirectory
2. Update `__init__.py` to export functions
3. Add tests in `test/` directory
4. Update configuration in `config.yaml` if needed

### Debugging

Enable debug logging in `config.yaml`:

```yaml
logging:
  level: "DEBUG"
  file: "logs/ambedkargpt.log"
```

## 📝 Requirements

Key dependencies:
- `sentence-transformers`: Semantic embeddings
- `spacy`: Named entity recognition
- `networkx`: Graph processing
- `langchain`: LLM orchestration
- `chromadb`: Vector storage
- `pypdf`: PDF processing

See `requirements.txt` for complete list.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

Built to preserve and make accessible the writings of Dr. B.R. Ambedkar, architect of the Indian Constitution and champion of social justice.

## 🐛 Troubleshooting

### Import Errors
```bash
# Ensure you're in the project root
cd c:\Users\taniy\Desktop\ragas_assignment\ambedkargpt

# Verify Python path
python test_imports.py
```

### Missing Models
```bash
# Download spaCy model
python -m spacy download en_core_web_sm
```

### Ollama Connection
```bash
# Ensure Ollama is running
ollama serve

# Pull required model
ollama pull llama3:8b
```

## 📞 Support

For issues or questions, please check:
1. This README
2. Configuration in `config.yaml`
3. Test scripts in `test/` directory
