import requests
from dotenv import load_dotenv
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
print("KEY FOUND:", bool(OPENROUTER_API_KEY))
print("KEY PREFIX:", OPENROUTER_API_KEY[:8] if OPENROUTER_API_KEY else None)
print("KEY LENGTH:", len(OPENROUTER_API_KEY) if OPENROUTER_API_KEY else 0)
def ask_llm(question, context):

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "deepseek/deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "Answer the question using only the provided context. "
                    "If the answer is not present in the context, say: "
                    "\"I don't know based on the provided information.\""
                )
            },
            {
                "role": "user",
                "content": f"""
Context:
{context}

Question:
{question}
"""
            }
        ]
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload
    )

    response.raise_for_status()

    result = response.json()

    return result["choices"][0]["message"]["content"]