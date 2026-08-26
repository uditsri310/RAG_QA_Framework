from rag_graph import rag_graph


print("===== RAG CHATBOT =====")
print("Type 'exit' to quit.\n")


while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    result = rag_graph.invoke({
        "question": question
    })

    answer = result["answer"]

    print("\nBot:", answer)
    print()