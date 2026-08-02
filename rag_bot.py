import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# ======================================
# Configuration
# ======================================

PDF_PATH = "./Detailed_Cricket_History.pdf"
VECTOR_DB = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:0.5b"

# ======================================
# Load Embedding Model
# ======================================

print("Loading Embedding Model...")

embedding = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

# ======================================
# Create Vector DB if not exists
# ======================================

if not os.path.exists(VECTOR_DB):

    print("\nVector DB not found")
    print("Creating Vector Database...\n")

    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    print(f"Pages Loaded : {len(documents)}")
    print(f"Chunks Created : {len(chunks)}")

    db = FAISS.from_documents(
        chunks,
        embedding
    )

    db.save_local(VECTOR_DB)

    print("\nFAISS Vector Database Created Successfully!")

else:

    print("\nLoading Existing Vector Database...")

    db = FAISS.load_local(
        VECTOR_DB,
        embedding,
        allow_dangerous_deserialization=True
    )

# ======================================
# Retriever
# ======================================

retriever = db.as_retriever(
    search_kwargs={
        "k": 3
    }
)

# ======================================
# Ollama LLM
# ======================================

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)

# ======================================
# Chat Loop
# ======================================

print("\n===================================")
print(" Cricket History RAG Chatbot")
print(" Type 'exit' to quit")
print("===================================\n")

while True:

    question = input("You : ")

    if question.lower() == "exit":
        print("\nGood Bye!")
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
You are an AI Assistant.

Answer ONLY from the given context.

If the answer is not present in the context,
reply exactly:

I couldn't find that information in the document.

-------------------------
Context:

{context}

-------------------------

Question:

{question}

Answer:
"""

    response = llm.invoke(prompt)

    print("\nAssistant:\n")
    print(response.content)

    print("\n----------------------------")
    print("Retrieved Chunks")
    print("----------------------------")

    for i, doc in enumerate(docs, start=1):

        page = doc.metadata.get("page", "Unknown")

        print(f"\nChunk {i} | Page {page + 1}")
        print("-" * 50)
        print(doc.page_content[:300])