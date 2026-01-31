from langchain_community.llms import Ollama


class IntentRouter:
    def __init__(self, model_name="tinyllama"):
        # CPU-safe lightweight model
        self.llm = Ollama(
            model=model_name,
            temperature=0
        )

    def route(self, user_query: str) -> str:
        """
        Decide which agent should handle the request.
        Conservative routing with hard rules + LLM fallback.
        """

        query_lower = user_query.lower()

        # ❌ Hard reject: non-learning / casual requests
        non_learning_keywords = [
            "joke", "funny", "story", "poem", "song",
            "chat", "talk", "entertain"
        ]

        for word in non_learning_keywords:
            if word in query_lower:
                return "unknown"

        # ✅ Hard accept: clear learning questions
        question_keywords = [
            "what is", "what are", "explain", "define",
            "how does", "why does", "meaning of"
        ]

        for phrase in question_keywords:
            if phrase in query_lower:
                return "explainer"

        # 🤖 LLM fallback (only if rules didn't decide)
        prompt = f"""
You are a STRICT intent classification agent.

ONLY classify as 'explainer' if the user is asking to:
- learn a concept
- understand educational or technical material

Otherwise classify as 'unknown'.

User request:
"{user_query}"

Respond with ONLY ONE WORD:
explainer OR unknown
"""

        decision = self.llm.invoke(prompt).strip().lower()

        if decision not in ["explainer", "unknown"]:
            return "unknown"

        return decision
