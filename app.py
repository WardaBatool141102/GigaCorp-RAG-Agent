import streamlit as st
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Groq API Key Setup (Paste your key here)
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
st.title("🤖 GigaCorp Support Agent")
st.write("Welcome! Ask me anything about GigaCorp's policies.")

# 2. Setup Data and AI (Using cache for performance)
@st.cache_resource
def setup_rag():
    # Load the document
    loader = TextLoader("company_faq.txt")
    docs = loader.load()
    
    # Split text into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    
    # Create a Vector Database
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever()
    
    # Connect to Groq Llama 3 Model
    llm = ChatGroq(model_name="llama-3.1-8b-instant")
    
    # Define the Bot's behavior (Prompt)
    system_prompt = (
        "You are a helpful support agent for GigaCorp. "
        "Use the following context to answer the user's question. "
        "If you don't know the answer, say that you don't know. "
        "Always cite the source document 'company_faq.txt' at the end of your answer.\n\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # Create the RAG Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# Initialize the AI chain
rag_chain = setup_rag()

# 3. Chat memory (Save conversation history)
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Get user input and fetch AI response
user_input = st.chat_input("Type your question here (e.g., Do you ship to India?)...")

if user_input:
    # Display user message on screen
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
        
    # Get AI response and display it on screen
    with st.chat_message("assistant"):
        response = rag_chain.invoke({"input": user_input})
        answer = response["answer"]
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})