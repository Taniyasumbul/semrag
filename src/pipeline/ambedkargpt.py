from src.chunking import semantic_chunk


def load_pdf():
    with open("data/Ambedkar_book.pdf", "r", errors="ignore") as f:
        return f.read()


def main():
    text = load_pdf()
    chunks = semantic_chunk(text)
    print("Chunks created:", len(chunks))
    print(chunks[:2])


if __name__ == "__main__":
    main()
