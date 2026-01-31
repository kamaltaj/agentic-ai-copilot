from langchain_community.llms import Ollama

llm = Ollama(model="tinyllama")

response = llm.invoke(
    "Explain deadlock in operating systems in simple terms."
)

print(response)
