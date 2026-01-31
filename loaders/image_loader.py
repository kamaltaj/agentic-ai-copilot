from PIL import Image
import pytesseract


class ImageLoader:
    def load(self, image_path: str) -> str:
        """
        Extract text from an image using OCR.
        """

        image = Image.open(image_path)
        text = pytesseract.image_to_string(image)

        if not text.strip():
            raise ValueError("No readable text found in image")

        return text
