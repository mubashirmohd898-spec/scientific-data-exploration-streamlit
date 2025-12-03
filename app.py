import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.agents import initialize_agent, Tool
from langchain.tools import PythonREPLTool
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader

load_dotenv()

st.set_page_config(page_title="Multimodal Scientific Data Exploration Assistant", layout="wide")

st.title("🔬 Multimodal Scientific Data Exploration Assistant")
st.write("Upload CSV / PDF files, initialize the AI agent, and ask questions about the data.")

# ------------------------------------------------------------------------------------
# UI — File upload
# ------------------------------------------------------------------------------------
csv_file = st.file_uploader("📂 Upload CSV file (optional)", type=["csv"])
pdf_files = st.file_uploader("📄 Upload PDF files (optional)", type=["pdf"], accept_multiple_files=True)

uploaded_csv_path = None
uploaded_pdf_paths = []

if csv_file:
    uploaded_csv_path = os.path.join("uploaded_" + csv_file.name)
    with open(uploaded_csv_path, "wb") as f:
        f.write(csv_file.read())
    st.success(f"CSV uploaded: {uploaded_csv_path}")

if pdf_files:
    for pdf in pdf_files:
        path = os.path.join("uploaded_" + pdf.name)
        with open(path, "wb") as f:
            f.write(pdf.read())
        uploaded_pdf_paths.append(path)
    st.success(f"{len(uploaded_pdf_paths)} PDF(s) uploaded successfully.")

# ------------------------------------------------------------------------------------
# Build AI agent
# ------------------------------------------------------------------------------------
if "agent" not in st.session_state:
    st.session_state["agent"] = None

if st.button("🚀 Initialize Agent"):
    try:
        llm = ChatOpenAI(model=os.getenv("LLM_MODEL_NAME", "gpt-4o-mini"), temperature=0.0)
        tools = [PythonREPLTool()]

        # PDF RAG search (optional)
        if uploaded_pdf_paths:
            embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-large"))
            docs = []
            for p in uploaded_pdf_paths:
                loader = PyPDFLoader(p)
                docs.extend(loader.load_and_split())
            db = FAISS.from_documents(docs, embeddings)

            def search_pdf(query: str, k: int = 4):
                results = db.similarity_search(query, k=k)
                return "\n\n".join([r.page_content for r in results])

            tools.append(Tool(name="pdf_search", func=search_pdf,
                              description="Search uploaded PDFs for relevant passages."))

        agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent="chat-zero-shot-react-description",
            verbose=False,
        )
        st.session_state["agent"] = agent
        st.success("Agent initialized. You can now ask questions!")
    except Exception as e:
        st.error(f"Agent initialization failed: {e}")

# ------------------------------------------------------------------------------------
# Ask questions
# ------------------------------------------------------------------------------------
query = st.text_area("🧠 Ask a question about the uploaded CSV or PDFs:", height=140)

if st.session_state.get("agent") and st.button("💬 Run Query"):
    agent = st.session_state["agent"]

    context = ""
    if uploaded_csv_path:
        context += f"\nCSV file path: {uploaded_csv_path}\n"
    if uploaded_pdf_paths:
        context += f"PDF files: {', '.join(uploaded_pdf_paths)}\n"

    full_prompt = context + "\nUser question: " + query

    try:
        with st.spinner("AI is thinking..."):
            response = agent.run(full_prompt)
        st.subheader("🟢 Response")
        st.write(response)
    except Exception as e:
        st.error(f"Agent error: {e}")

# ------------------------------------------------------------------------------------
# Plotting — optional visualization tool for CSV
# ------------------------------------------------------------------------------------
if uploaded_csv_path:
    df = pd.read_csv(uploaded_csv_path)
    st.subheader("📊 CSV Preview")
    st.dataframe(df)

    col_x = st.selectbox("X-axis column", df.columns)
    col_y = st.selectbox("Y-axis column", df.columns)

    if st.button("📈 Plot Scatter Chart"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df[col_x], df[col_y])
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        ax.set_title("Scatter Plot")
        st.pyplot(fig)

st.markdown("---")
st.write("💡 Example prompts:")
st.code("""
Load the CSV and compute correlation between two columns.
Plot column A vs column B and save the image.
Search uploaded PDFs for 'methodology' and summarize.
""")
