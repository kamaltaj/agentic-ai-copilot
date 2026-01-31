from knowledge.ingestion import ContentIngestor
from knowledge.chunking import TextChunker
from knowledge.vector_store import VectorStoreManager

from core.intent_router import IntentRouter

from agents.explainer_agent import ExplainerAgent
from agents.question_generator_agent import QuestionGeneratorAgent
from agents.doubt_resolver_agent import DoubtResolverAgent

from loaders.pdf_loader import PDFLoader
from loaders.image_loader import ImageLoader

from memory.session_memory import SessionMemory

from sklearn.metrics.pairwise import cosine_similarity


# ---------- Utility Functions ----------

def format_chat_history(history):
    return "\n".join([f"{h['role']}: {h['content']}" for h in history])


def is_semantic_followup(
    current_query: str,
    previous_query: str,
    embedding_model,
    similarity_threshold: float = 0.4,
    max_words: int = 6
) -> bool:
    """
    Detect semantic follow-up using embeddings
    """

    if not previous_query:
        return False

    # Long questions are usually fresh queries
    if len(current_query.split()) > max_words:
        return False

    curr_emb = embedding_model.embed_query(current_query)
    prev_emb = embedding_model.embed_query(previous_query)

    similarity = cosine_similarity(
        [curr_emb],
        [prev_emb]
    )[0][0]

    # Short + low similarity → follow-up
    return similarity < similarity_threshold


def resolve_query(user_query, session_memory, embedding_model):
    """
    Resolve the effective query used for BOTH retrieval and answering
    """

    last_user_query = None
    for item in reversed(session_memory.get()):
        if item["role"] == "user":
            last_user_query = item["content"]
            break

    if last_user_query and is_semantic_followup(
        current_query=user_query,
        previous_query=last_user_query,
        embedding_model=embedding_model
    ):
        return last_user_query

    return user_query


# ---------- Main Application ----------

def main():
    print("Agentic AI Copilot v1 — starting up...")
    print("Type 'exit' to quit.\n")

    # ---------- Choose Input Type ----------
    print("Choose input type:")
    print("1. Use sample text")
    print("2. Load a PDF file")
    print("3. Load an image (OCR)")

    choice = input("Enter choice (1 / 2 / 3): ").strip()

    if choice == "2":
        pdf_path = input("Enter PDF file path: ").strip()
        loader = PDFLoader()
        content = loader.load(pdf_path)

    elif choice == "3":
        image_path = input("Enter image file path: ").strip()
        loader = ImageLoader()
        content = loader.load(image_path)

    else:
        content = """
        Deadlock is a situation in operating systems where a set of processes
        are blocked because each process is holding a resource and waiting
        for another resource held by another process.
        """

    try:
        if not content.strip():
            raise ValueError("No text could be extracted from the input.")

        # ---------- Knowledge Preparation ----------
        ingestor = ContentIngestor()
        ingestor.ingest_text(content)
        text = ingestor.get_content()

        chunker = TextChunker(chunk_size=200, overlap=30)
        chunks = chunker.chunk_text(text)

        vector_manager = VectorStoreManager()
        vector_manager.build_from_chunks(chunks)
        retriever = vector_manager.get_retriever(k=2)

        embedding_model = vector_manager.get_embedding_model()

        router = IntentRouter()
        session_memory = SessionMemory()

        # ---------- Conversation Loop ----------
        while True:
            user_query = input("\nYou: ").strip()

            if not user_query:
                print("Please enter a valid question.")
                continue

            if user_query.lower() == "exit":
                print("\nGoodbye 👋")
                break

            chat_history = format_chat_history(session_memory.get())

            decision = router.route(user_query)
            print(f"\n[Router Decision → {decision.upper()}]")

            retrieved_chunks = []
            resolved_query = user_query

            if decision in ["explainer", "question_generator", "doubt_resolver"]:
                resolved_query = resolve_query(
                    user_query,
                    session_memory,
                    embedding_model
                )

                relevant_docs = retriever.invoke(resolved_query)
                retrieved_chunks = [doc.page_content for doc in relevant_docs]

            # ---------- Agent Execution ----------
            if decision == "explainer":
                explainer = ExplainerAgent()
                answer = explainer.explain(
                    question=resolved_query,
                    retrieved_chunks=retrieved_chunks,
                    chat_history=chat_history
                )

                print("\nAssistant (Explainer):")
                print(answer)

                session_memory.add("user", user_query)
                session_memory.add("assistant", answer)

            elif decision == "question_generator":
                question_agent = QuestionGeneratorAgent()
                questions = question_agent.generate_questions(retrieved_chunks)

                print("\nAssistant (Question Generator):")
                print(questions)

            elif decision == "doubt_resolver":
                doubt_agent = DoubtResolverAgent()
                response = doubt_agent.resolve_doubt(
                    question=resolved_query,
                    retrieved_chunks=retrieved_chunks,
                    chat_history=chat_history
                )

                print("\nAssistant (Doubt Resolver):")
                print(response)

                session_memory.add("user", user_query)
                session_memory.add("assistant", response)

            else:
                print("\nAssistant:")
                print("I am not sure how to handle this request yet.")

    except ValueError as e:
        print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()