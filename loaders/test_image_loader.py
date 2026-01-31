from loaders.image_loader import ImageLoader

if __name__ == "__main__":
    loader = ImageLoader()
    text = loader.load("sample_image.jpg")

    print("\n----- OCR TEXT START -----\n")
    print(text)
    print("\n----- OCR TEXT END -----\n")
