from langchain_community.llms import Ollama


class ExplainerAgent:
    def __init__(self, model_name="mistral"):
        self.llm = Ollama(model=model_name)

    def explain(
        self,
        question: str,
        retrieved_chunks: list[str],
        chat_history: str = ""
    ) -> str:
        """
        Explain the concept ONLY using retrieved content.
        Assumes retrieval + query resolution already handled upstream.
        """

        # Safety: no retrieved knowledge
        if not retrieved_chunks:
            return "I don't know based on the provided content."

        context = "\n".join(retrieved_chunks)

        prompt = f"""
You are an AI tutor.

Conversation so far:
{chat_history}

STRICT RULES:
- Use ONLY the information in the context.
- Do NOT use outside knowledge.
- If the context does not contain the answer, say:
  "I don't know based on the provided content."

Context:
{context}

Question:
{question}

Explain clearly and concisely.
"""

        return self.llm.invoke(prompt)