from knowledge.ingestion import ContentIngestor
from knowledge.chunking import TextChunker
from knowledge.vector_store import VectorStoreManager

from loaders.pdf_loader import PDFLoader
from loaders.image_loader import ImageLoader

# ---------- CHOOSE INPUT ONCE ----------
USE_SAMPLE = True        # set False if using PDF/image
PDF_PATH = "sample.pdf"
IMAGE_PATH = "sample_image.jpg"


def run_ingestion():
    print("\n[INGESTION] Starting one-time ingestion...")

    # 1️⃣ Load content
    if USE_SAMPLE:
        content = """
        Deadlock is a situation in operating systems where a set of processes
        are blocked because each process is holding a resource and waiting
        for another resource held by another process.
        """
    else:
        # Uncomment one
        # content = PDFLoader().load(PDF_PATH)
        content = ImageLoader().load(IMAGE_PATH)

    if not content.strip():
        raise ValueError("No content extracted")

    # 2️⃣ Ingest
    ingestor = ContentIngestor()
    ingestor.ingest_text(content)

    text = ingestor.get_content()

    # 3️⃣ Chunk
    chunker = TextChunker(chunk_size=200, overlap=30)
    chunks = chunker.chunk_text(text)

    # 4️⃣ Vector Store
    vector_manager = VectorStoreManager()
    vector_manager.build_from_chunks(chunks)

    print("[INGESTION] Vector store built successfully ✅")


if __name__ == "__main__":
    run_ingestion()
