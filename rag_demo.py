from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

import os
os.environ["OPENAI_API_KEY"] = "sk-CkwmWGXzyUz9okUNA2uwvQ"

# Load both PDFs
loader1 = PyPDFLoader(r"C:\Users\Administrator\Desktop\SEBI\file1.pdf")
loader2 = PyPDFLoader("c:/Users/Administrator/Desktop/SEBI/file2.pdf")

docs1 = loader1.load()
docs2 = loader2.load()

# Merge both document lists
docs = docs1 + docs2

# Split the text into smaller, overlapping chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

print(f"Total chunks created: {len(chunks)}")
print(chunks[0])  # preview one chunk

#Step 3: Creating embeddings and storing them in a vector database (FAISS).

from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Create embeddings (this converts your text chunks into numerical vectors)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create a FAISS vector store (in-memory)
vectorstore = FAISS.from_documents(chunks, embeddings)

print("✅ Vector store created successfully with all PDF embeddings!")

#step 4 Step 4: Create Retriever + Query the data (RAG core)

