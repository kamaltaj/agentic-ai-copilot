from flask import Flask, render_template, request

# ---------- Core System ----------
from knowledge.ingestion import ContentIngestor
from knowledge.chunking import TextChunker
from knowledge.vector_store import VectorStoreManager
from core.intent_router import IntentRouter

# ---------- Agents ----------
from agents.explainer_agent import ExplainerAgent
from agents.doubt_resolver_agent import DoubtResolverAgent
from agents.question_generator_agent import QuestionGeneratorAgent

# ---------- Session Memory (FIXED IMPORT) ----------
import session_memory
SessionMemory = session_memory.SessionMemory


app = Flask(__name__)

# ======================================================
# 🔹 PREPARE KNOWLEDGE ONCE (VERY IMPORTANT)
# ======================================================

SAMPLE_TEXT = """
Deadlock is a situation in operating systems where a set of processes
are blocked because each process is holding a resource and waiting
for another resource held by another process.
"""

print("[BOOT] Preparing knowledge base...")

ingestor = ContentIngestor()
ingestor.ingest_text(SAMPLE_TEXT)

chunker = TextChunker(chunk_size=200, overlap=30)
chunks = chunker.chunk_text(ingestor.get_content())

vector_manager = VectorStoreManager()
vector_manager.build_from_chunks(chunks)

retriever = vector_manager.get_retriever(k=2)

router = IntentRouter()
session_memory = SessionMemory()

print("[BOOT] System ready 🚀")


# ======================================================
# 🔹 ROUTES
# ======================================================

@app.route("/", methods=["GET", "POST"])
def index():
    response = ""

    if request.method == "POST":
        user_query = request.form.get("query", "").strip()

        if not user_query:
            return render_template("index.html", response="Please enter a question.")

        # ---------- Load Memory ----------
        memory_vars = session_memory.load()
        chat_history = memory_vars.get("chat_history", "")

        # ---------- Intent Routing ----------
        decision = router.route(user_query)

        # ---------- Retrieval ----------
        relevant_docs = retriever.invoke(user_query)
        retrieved_chunks = [doc.page_content for doc in relevant_docs]

        # ---------- Agent Execution ----------
        if decision == "explainer":
            agent = ExplainerAgent()
            response = agent.explain(
                question=user_query,
                retrieved_chunks=retrieved_chunks,
                chat_history=chat_history
            )
            session_memory.save(user_query, response)

        elif decision == "doubt_resolver":
            agent = DoubtResolverAgent()
            response = agent.resolve_doubt(
                question=user_query,
                retrieved_chunks=retrieved_chunks,
                chat_history=chat_history
            )
            session_memory.save(user_query, response)

        elif decision == "question_generator":
            agent = QuestionGeneratorAgent()
            response = agent.generate_questions(retrieved_chunks)
