import argparse
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


GEMINI_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 4

load_dotenv()


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _require_google_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")
    return api_key


def _get_google_api_key() -> str:
    return _require_google_api_key()


def build_retriever(pdf_path: Path, persist_dir: Path | None = None):
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(persist_dir) if persist_dir else None,
    )
    return vectorstore.as_retriever(search_kwargs={"k": DEFAULT_TOP_K})


def build_rag_chain(retriever, model: str):
    template = """Answer the question based only on the following context from the PDF:
{context}

Question: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatGoogleGenerativeAI(model=model, temperature=0, api_key=_get_google_api_key())

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def answer_question(pdf_path: Path, question: str, model: str, persist_dir: Path | None = None) -> str:
    _require_google_api_key()
    retriever = build_retriever(pdf_path, persist_dir=persist_dir)
    rag_chain = build_rag_chain(retriever, model=model)
    return rag_chain.invoke(question)


def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG over a PDF file with LangChain.")
    parser.add_argument("pdf_path", help="Path to the PDF file to index")
    parser.add_argument("question", help="Question to ask about the PDF")
    parser.add_argument(
        "--model",
        default=GEMINI_MODEL_NAME,
        help=f"Gemini chat model to use (default: {GEMINI_MODEL_NAME})",
    )
    parser.add_argument(
        "--persist-dir",
        default="chroma_db",
        help="Directory to persist the Chroma index",
    )
    return parser.parse_args()


def run_streamlit_app():
    import streamlit as st

    st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="wide")
    st.title("PDF RAG Assistant")
    st.write("Upload a PDF, ask a question, and get an answer grounded in the document.")

    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input("Google API key", type="password", help="Stored only for this session.")
        model = st.text_input("Model", value=GEMINI_MODEL_NAME)
        persist_dir_text = st.text_input("Chroma persist directory", value="chroma_db")

    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    question = st.text_area("Question", placeholder="Ask something about the PDF...")
    run_button = st.button("Build index and answer", type="primary")

    if run_button:
        if not uploaded_pdf:
            st.error("Upload a PDF before running the query.")
            return
        if not api_key:
            st.error("Enter a Google API key in the sidebar.")
            return
        if not question.strip():
            st.error("Enter a question.")
            return

        os.environ["GOOGLE_API_KEY"] = api_key.strip()
        os.environ["GOOGLE_GENAI_API_KEY"] = api_key.strip()

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_pdf_path = Path(temp_dir) / uploaded_pdf.name
            temp_pdf_path.write_bytes(uploaded_pdf.getbuffer())

            with st.spinner("Indexing the PDF and generating an answer..."):
                answer = answer_question(
                    temp_pdf_path,
                    question.strip(),
                    model=model.strip() or GEMINI_MODEL_NAME,
                    persist_dir=Path(persist_dir_text.strip()) if persist_dir_text.strip() else None,
                )

        st.subheader("Answer")
        st.write(answer)


def main():
    _require_google_api_key()

    args = parse_args()
    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    persist_dir = Path(args.persist_dir) if args.persist_dir else None
    answer = answer_question(pdf_path, args.question, model=args.model, persist_dir=persist_dir)
    print(answer)


if __name__ == "__main__":
    if _is_streamlit_runtime():
        run_streamlit_app()
    else:
        main()
