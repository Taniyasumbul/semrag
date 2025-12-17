"""
Data Loading and Preprocessing
Load PDF and clean text
"""

import pypdf
import re
from pathlib import Path
from typing import Optional


class DataLoader:
    """Load and preprocess documents"""
    
    def __init__(self, data_path: str = "data/raw/"):
        self.data_path = Path(data_path)
        
    def load_pdf(self, filename: str) -> str:
        """Load text from PDF file"""
        filepath = self.data_path / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"PDF file not found: {filepath}")
        
        print(f"Loading PDF: {filepath}")
        
        text = ""
        with open(filepath, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            print(f"Total pages: {num_pages}")
            
            for i, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += page_text + "\n"
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{num_pages} pages...")
        
        print(f"Extracted {len(text)} characters")
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess extracted text"""
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\s*\n', '\n', text, flags=re.MULTILINE)
        
        # Remove headers/footers
        text = re.sub(r'DR\.\s*BABASAHEB\s*AMBEDKAR.*?\n', '', text, flags=re.IGNORECASE)
        text = re.sub(r'ANNIHILATION\s*OF\s*CASTE.*?\n', '', text, flags=re.IGNORECASE)
        text = re.sub(r'CASTES\s*IN\s*INDIA.*?\n', '', text, flags=re.IGNORECASE)
        
        # Fix common OCR issues
        text = text.replace('ﬁ', 'fi')
        text = text.replace('ﬂ', 'fl')
        text = text.replace('–', '-')
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        # Remove extra newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
    
    def load_and_preprocess(self, filename: str = "Ambedkar_book.pdf") -> str:
        """Load PDF and preprocess in one step"""
        raw_text = self.load_pdf(filename)
        cleaned_text = self.clean_text(raw_text)
        
        print(f"Text cleaning complete. Final length: {len(cleaned_text)} characters")
        return cleaned_text
    
    def save_text(self, text: str, output_filename: str):
        """Save processed text to file"""
        output_path = Path("data/processed") / output_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        
        print(f"Saved processed text to: {output_path}")


if __name__ == "__main__":
    loader = DataLoader()
    text = loader.load_and_preprocess("Ambedkar_book.pdf")
    loader.save_text(text, "ambedkar_book_cleaned.txt")
    print("\nFirst 500 characters:")
    print(text[:500])