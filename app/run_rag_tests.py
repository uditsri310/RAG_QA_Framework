import json

from openai import base_url

from rag_graph import rag_graph

from ragas import EvaluationDataset, evaluate

from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")



# ==========================================
# 1. LOAD TEST CASES
# ==========================================

with open(
    "test_data/rag_test_cases.json",
    "r",
    encoding="utf-8"
) as file:

    test_cases = json.load(file)


# ==========================================
# 2. RUN OUR RAG ON TEST CASES
# ==========================================

data = []

for test_case in test_cases:

    question = test_case["user_input"]

    print(f"\nTesting: {question}")

    result = rag_graph.invoke({
        "question": question
    })

    data.append({
        "user_input": question,
        "retrieved_contexts": result["retrieved_contexts"],
        "response": result["answer"],
        "reference": test_case["reference"]
    })


# ==========================================
# 3. CREATE RAGAS DATASET
# ==========================================

dataset = EvaluationDataset.from_list(data)


# ==========================================
# 4. RAGAS METRICS
# ==========================================

metrics = [
    Faithfulness(),
    AnswerRelevancy(),
    ContextPrecision(),
    ContextRecall()
]


# ==========================================
# 5. EVALUATOR LLM
# ==========================================

evaluator_llm = ChatOpenAI(
    model="deepseek/deepseek-chat",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)


# ==========================================
# 6. EVALUATOR EMBEDDINGS
# ==========================================

evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 7. RUN RAGAS
# ==========================================

result = evaluate(
    dataset,
    metrics=metrics,
    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)


# ==========================================
# 8. PRINT RESULTS
# ==========================================

print("\n========== RAGAS EVALUATION ==========")

print(
    "Faithfulness      :",
    result["faithfulness"]
)

print(
    "Answer Relevance  :",
    result["answer_relevancy"]
)

print(
    "Context Precision :",
    result["context_precision"]
)

print(
    "Context Recall    :",
    result["context_recall"]
)