from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


class VectorStoreManager:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = None

    def build_from_chunks(self, chunks):
        """
        Build FAISS vector store from text chunks
        """
        self.vector_store = FAISS.from_texts(
            texts=chunks,
            embedding=self.embeddings
        )

    def get_retriever(self, k=2):
        """
        Return retriever for similarity search
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call build_from_chunks() first.")

        return self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )

    def get_embedding_model(self):
        """
        Expose embedding model if needed elsewhere
        """
        return self.embeddings
