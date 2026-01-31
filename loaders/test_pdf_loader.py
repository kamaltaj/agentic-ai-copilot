from loaders.pdf_loader import PDFLoader

if __name__ == "__main__":
    loader = PDFLoader()
    text = loader.load("sample.pdf")

    print("\n----- PDF TEXT START -----\n")
    print(text[:1500])
    print("\n----- PDF TEXT END -----\n")
