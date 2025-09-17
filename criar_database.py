from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

PASTA_BASE = "base"

def criar_db():
    documents = load_docs()
    chunks = split_text(documents)
    vectorize_chunks(chunks) #embedding

def load_docs():
    loader = PyPDFDirectoryLoader(PASTA_BASE)
    documents = loader.load()
    return documents

def split_text(documents):
    separator_documents = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=250,
        length_function=len,
        add_start_index=True
    )
    chunks = separator_documents.split_documents(documents)
    return chunks

def vectorize_chunks(chunks):
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")


criar_db()