from langchain_community.llms import Ollama


class DoubtResolverAgent:
    def __init__(self, model_name="mistral"):
        self.llm = Ollama(model=model_name)

    def resolve_doubt(
        self,
        question: str,
        retrieved_chunks: list[str],
        chat_history: str = ""
    ) -> str:
        """
        Re-explain the concept in simpler terms using ONLY retrieved content.
        """

        if not retrieved_chunks:
            return "I don't know based on the provided content."

        context = "\n".join(retrieved_chunks)

        prompt = f"""
You are a patient tutor.

Conversation so far:
{chat_history}

STRICT RULES:
- Use ONLY the information in the context.
- Do NOT add external knowledge.
- If the answer is missing, say:
  "I don't know based on the provided content."

Context:
{context}

Student doubt:
"{question}"

Explain again in very simple words.
Use an example or analogy if possible.
"""

        return self.llm.invoke(prompt)