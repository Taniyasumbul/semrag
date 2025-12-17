"""
AmbedkarGPT - Main Entry Point
Command-line interface for the knowledge graph RAG system
"""

import argparse
import sys
from pathlib import Path

from src.pipeline.pipeline import AmbedkarGPTPipeline


def build_mode(args):
    """Build the complete pipeline"""
    print("Building AmbedkarGPT pipeline...")
    
    pipeline = AmbedkarGPTPipeline(config_path=args.config)
    pipeline.build_full_pipeline(pdf_filename=args.pdf)
    
    print("\nPipeline built successfully!")
    print("You can now query the system using: python main.py --mode query")


def query_mode(args):
    """Query the system"""
    pipeline = AmbedkarGPTPipeline(config_path=args.config)
    
    # Load existing pipeline
    pipeline_path = "data/processed/pipeline.pkl"
    if not Path(pipeline_path).exists():
        print("Error: Pipeline not found. Please build the pipeline first:")
        print("  python main.py --mode build")
        sys.exit(1)
    
    pipeline.load_pipeline(pipeline_path)
    
    if args.question:
        # Single question mode
        result = pipeline.query(args.question)
        print("\n" + "="*60)
        print(f"Question: {result['question']}")
        print("="*60)
        print(f"\nAnswer:\n{result['answer']}")
        print("\n" + "="*60)
    else:
        print("Error: Please provide a question using --question")
        sys.exit(1)


def interactive_mode(args):
    """Interactive query mode"""
    pipeline = AmbedkarGPTPipeline(config_path=args.config)
    
    # Load existing pipeline
    pipeline_path = "data/processed/pipeline.pkl"
    if not Path(pipeline_path).exists():
        print("Error: Pipeline not found. Please build the pipeline first:")
        print("  python main.py --mode build")
        sys.exit(1)
    
    pipeline.load_pipeline(pipeline_path)
    
    print("\n" + "="*60)
    print("AmbedkarGPT - Interactive Mode")
    print("="*60)
    print("Ask questions about Dr. B.R. Ambedkar's work.")
    print("Type 'exit' or 'quit' to end the session.\n")
    
    while True:
        try:
            question = input("Question: ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break
            
            if not question:
                continue
            
            result = pipeline.query(question)
            print(f"\nAnswer:\n{result['answer']}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="AmbedkarGPT - Knowledge Graph RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build the pipeline
  python main.py --mode build
  
  # Query the system
  python main.py --mode query --question "What did Ambedkar say about caste?"
  
  # Interactive mode
  python main.py --mode interactive
  
  # Use custom PDF
  python main.py --mode build --pdf my_document.pdf
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['build', 'query', 'interactive'],
        help='Operation mode: build, query, or interactive'
    )
    
    parser.add_argument(
        '--question',
        type=str,
        help='Question to ask (for query mode)'
    )
    
    parser.add_argument(
        '--pdf',
        type=str,
        default='Ambedkar_book.pdf',
        help='PDF filename to process (default: Ambedkar_book.pdf)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Configuration file path (default: config.yaml)'
    )
    
    args = parser.parse_args()
    
    # Route to appropriate mode
    if args.mode == 'build':
        build_mode(args)
    elif args.mode == 'query':
        query_mode(args)
    elif args.mode == 'interactive':
        interactive_mode(args)


if __name__ == "__main__":
    main()
