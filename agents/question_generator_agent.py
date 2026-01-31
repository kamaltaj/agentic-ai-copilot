from langchain_community.llms import Ollama


class QuestionGeneratorAgent:
    def __init__(self, model_name="mistral"):
        self.llm = Ollama(model=model_name)

    def generate_questions(self, retrieved_chunks: list[str]) -> str:
        """
        Generate exam/viva questions ONLY from retrieved content.
        """

        if not retrieved_chunks:
            return "No content available to generate questions."

        context = "\n".join(retrieved_chunks)

        prompt = f"""
You are an academic question generator.

Use ONLY the information in the context below.
Do NOT use external knowledge.

Context:
{context}

Task:
Generate 5 clear, exam-oriented questions that test understanding of the content.
Avoid answers. Only list questions.
"""

        return self.llm.invoke(prompt)
