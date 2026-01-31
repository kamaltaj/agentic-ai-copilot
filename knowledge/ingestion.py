class ContentIngestor:
    def __init__(self):
        self.raw_text = ""

    def ingest_text(self, text: str):
        if not isinstance(text, str):
            raise ValueError("Content must be a string")

        if not text.strip():
            raise ValueError("Empty content is not allowed")

        if len(text.strip()) < 50:
            raise ValueError("Content is too short to process")

        self.raw_text = text

    def get_content(self):
        return self.raw_text

