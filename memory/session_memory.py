class SessionMemory:
    def __init__(self):
        # Store conversation as list of turns
        self.chat_history = []

    def save(self, user_input: str, assistant_output: str):
        """
        Save a single interaction to memory
        """
        self.chat_history.append(f"User: {user_input}")
        self.chat_history.append(f"Assistant: {assistant_output}")

    def load(self):
        """
        Load memory in a structured way (LangChain-style)
        """
        return {
            "chat_history": "\n".join(self.chat_history)
        }

    def clear(self):
        """
        Optional: clear session memory
        """
        self.chat_history = []
