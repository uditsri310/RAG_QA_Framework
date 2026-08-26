import requests


def ask_llm(question, context):

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": "Bearer OPENROUTER_API_KEY_REMOVED",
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