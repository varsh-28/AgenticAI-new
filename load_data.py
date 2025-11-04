from langchain_community.document_loaders import PyPDFLoader, UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(pdf_path=None, excel_path=None):
    # Define your file paths here
    pdf_file = r"c:\\SAPDevelop\\QA_env.pdf"
    excel_file = r"c:\\SAPDevelop\\DC25.xlsx"
    
    documents = []
    
    try:
        if pdf_path:
            pdf_loader = PyPDFLoader(pdf_file)
            documents.extend(pdf_loader.load())
        
        if excel_path:
            excel_loader = UnstructuredExcelLoader(excel_file)
            documents.extend(excel_loader.load())
            
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        chunks = text_splitter.split_documents(documents)
        return chunks
    
    except Exception as e:
        print(f"Error loading documents: {str(e)}")
        return None