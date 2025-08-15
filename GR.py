import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load API key
load_dotenv()

# Load and split the PDF
loader = PyPDFLoader("Client 1 Pump Analysis.pdf")
pages = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(pages)
print(f"✅ Total Chunks: {len(docs)}")

# Use free HuggingFace Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Build vectorstore
vectorstore = FAISS.from_documents(docs, embeddings)

# Use OpenRouter GPT with langchain_openai
llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# Setup Retrieval Chain
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

# Query function
def query_for_client(question):
    print(f"\n❓ Question: {question}")
    response = rag_chain({"query": question})
    print(f"💬 Answer: {response['result']}")

# Run test query
if __name__ == "__main__":
    query_for_client("What is the pump machine condition mentioned?")
