# chatbot.py
from langchain_community import ConversationalRetrievalChain
from langchain_core.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI  # <-- uses OpenAI API directly
from load_data import load_documents
from build_vector_db import build_vector_db
import os

def main():
    print("🤖 Welcome to Local LangChain Chatbot!")

    # Set your OpenAI API key (replace YOUR_KEY or set env variable)
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = input("Enter your OpenAI API key: ").strip()

    # Step 1 – Load files
    pdf_path = input("Enter PDF file path (or press Enter to skip): ").strip() or None
    excel_path = input("Enter Excel file path (or press Enter to skip): ").strip() or None
    docs = load_documents(pdf_path, excel_path)

    # Step 2 – Build vector database
    db = build_vector_db(docs)

    # Step 3 – Initialize chatbot
    chat_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=chat_llm,
        retriever=db.as_retriever(search_kwargs={'k': 3}),
        memory=memory,
        return_source_documents=True
    )

    print("\n💬 You can now chat with your data! Type 'exit' to quit.\n")

    # Step 4 – Chat loop
    while True:
        user_query = input("You: ")
        if user_query.lower() in ['exit', 'quit']:
            print("👋 Goodbye!")
            break
        response = qa_chain.invoke({"question": user_query})
        print(f"Bot: {response['answer']}\n")

if __name__ == "__main__":
    main()
