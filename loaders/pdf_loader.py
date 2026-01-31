from pypdf import PdfReader


class PDFLoader:
    def load(self, file_path: str) -> str:
        """
        Extract text from a PDF file and return as a single string.
        """

        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        if not text.strip():
            raise ValueError("No readable text found in PDF")

        return text
