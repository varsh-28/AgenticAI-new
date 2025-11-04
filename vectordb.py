from dotenv import load_dotenv
import os
import sys

load_dotenv()

# Try OpenAI embeddings (new package or old path)
try:
    from langchain_openai import OpenAIEmbeddings  # preferred if installed
except Exception:
    try:
        from langchain.embeddings.openai import OpenAIEmbeddings
    except Exception:
        OpenAIEmbeddings = None

# Try HuggingFace embeddings (new package or community path)
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except Exception:
        HuggingFaceEmbeddings = None

# FAISS vectorstore (try community then core)
try:
    from langchain_community.vectorstores.faiss import FAISS
except Exception:
    try:
        from langchain.vectorstores import FAISS
    except Exception:
        FAISS = None

from load_data import load_documents

def build_vectordb(documents=None, fallback_to_local=True):
    if FAISS is None:
        print("FAISS vectorstore not available. Install faiss-cpu and correct langchain packages.")
        return None

    try:
        if documents is None:
            documents = load_documents(
                pdf_path=r"C:\SAPDevelop\QA_env.pdf",
                excel_path=r"C:\SAPDevelop\DC25.xlsx"
            )
        if not documents:
            print("No documents were loaded. Please check file paths.")
            return None

        # Prefer OpenAI embeddings
        if OpenAIEmbeddings is not None:
            try:
                print("Trying OpenAI embeddings (requires OPENAI_API_KEY and quota)...")
                embeddings = OpenAIEmbeddings()
                db = FAISS.from_documents(documents, embeddings)
                db.save_local("faiss_index_openai")
                print("Vector DB built with OpenAI embeddings: faiss_index_openai")
                return db
            except Exception as e:
                print("OpenAI embeddings failed:", e)

        # Fallback to HuggingFace local embeddings
        if fallback_to_local:
            if HuggingFaceEmbeddings is None:
                print("HuggingFaceEmbeddings import not available. Install langchain-huggingface and sentence-transformers.")
                print("Run: pip install -U langchain-huggingface sentence-transformers")
                return None
            try:
                print("Using local HuggingFace embeddings (sentence-transformers)...")
                # model_name can be changed; this is small and fast
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                db = FAISS.from_documents(documents, embeddings)
                db.save_local("faiss_index_local")
                print("Vector DB built with local HuggingFace embeddings: faiss_index_local")
                return db
            except ImportError as ie:
                # typically missing sentence-transformers
                print("Missing dependency for local embeddings:", ie)
                print("Install: pip install -U sentence-transformers")
                return None
            except Exception as e:
                print("Local HuggingFace fallback failed:", e)
                return None

        print("No available embedding method succeeded.")
        return None

    except Exception as e:
        print("Unhandled error building vector DB:", e)
        return None

if __name__ == "__main__":
    res = build_vectordb()
    if res is None:
        print("Failed to build vector database.")
        sys.exit(1)
    print("Done.")