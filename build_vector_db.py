from dotenv import load_dotenv
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from load_data import load_documents
import os

# Load .env (for OPENAI_API_KEY)
load_dotenv()

def build_vectordb(documents=None):
    """
    Build and save FAISS vector database from PDF/Excel files.
    Returns the vectorstore instance or None on failure.
    """
    try:
        # Load documents if not provided
        if documents is None:
            documents = load_documents(
                pdf_path=r"C:\SAPDevelop\QA_env.pdf",
                excel_path=r"C:\SAPDevelop\DC25.xlsx"
            )

        if not documents:
            print("❌ No documents were loaded. Please check file paths or formats.")
            return None

        print("🔹 Creating OpenAI embeddings...")
        embeddings = OpenAIEmbeddings()

        print("🔹 Building FAISS vector store...")
        vectorstore = FAISS.from_documents(documents, embeddings)

        print("💾 Saving vector store locally to 'faiss_index'...")
        vectorstore.save_local("faiss_index")

        print("✅ Vector database built and saved successfully!")
        return vectorstore

    except Exception as e:
        print(f"❌ Error building vector database: {e}")
        return None


def load_vectordb():
    """
    Load an existing FAISS vector database if it exists.
    Returns the loaded vectorstore or None on failure.
    """
    try:
        if not os.path.exists("faiss_index"):
            print("⚠️ No saved FAISS index found. Please run build_vectordb() first.")
            return None

        print("🔹 Loading saved FAISS vector store...")
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

        print("✅ FAISS vectorstore loaded successfully!")
        return vectorstore

    except Exception as e:
        print(f"❌ Error loading vector database: {e}")
        return None


if __name__ == "__main__":
    """
    When run directly:
      - If FAISS DB already exists → loads it.
      - Else builds a new one.
    """
    if os.path.exists("faiss_index"):
        print("📂 Found existing FAISS index — loading it...")
        db = load_vectordb()
    else:
        print("⚙️ No FAISS index found — building new one...")
        db = build_vectordb()

    if db:
        print("✅ Vector database is ready for use.")
    else:
        print("❌ Vector database could not be initialized.")
