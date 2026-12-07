import atexit
import json
import os
import re
import shutil
import tempfile
import threading
import time

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

API_BASE = "http://127.0.0.1:1234/v1"
API_KEY = "lm-studio"
MODEL = "qwen/qwen3-4b-2507"
db_file = "vector_store"
keyword_file = "keyword_store.json"
CLOSE_TAB_DELAY = 10  # seconds with no open tab before the saved document is deleted


def get_embeddings():
    return OpenAIEmbeddings(
        base_url=API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False,
        timeout=10,
        max_retries=0,
    )


def load_pdf_documents(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_documents_v1(documents):
    splitter = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type="percentile",
    )
    return splitter.split_documents(documents)


def create_db(docs, db_file):
    vector_store = FAISS.from_documents(docs, embedding=get_embeddings())
    vector_store.save_local(db_file)
    return vector_store


def create_or_append_db(docs, db_file):
    embedding = get_embeddings()
    if os.path.exists(db_file):
        print("Appending to existing vector store...")
        vector_store = FAISS.load_local(
            db_file, embedding, allow_dangerous_deserialization=True
        )
        vector_store.add_documents(docs)
    else:
        print("Creating a new vector store...")
        vector_store = FAISS.from_documents(docs, embedding=embedding)

    vector_store.save_local(db_file)
    return vector_store


def load_db(db_file):
    return FAISS.load_local(
        db_file, get_embeddings(), allow_dangerous_deserialization=True
    )


# ----- Searches the PDF by keywords
class KeywordStore:
    def __init__(self, docs):
        self.docs = docs

    def as_retriever(self, search_kwargs=None):
        k = (search_kwargs or {}).get("k", 3)
        return BM25Retriever.from_documents(
            self.docs,
            k=k,
            preprocess_func=lambda text: re.findall(r"\w+", text.lower()),
        )


def create_or_append_keyword_store(docs, file):
    all_docs = list(docs)
    if os.path.exists(file):
        all_docs = load_keyword_store(file).docs + all_docs
    with open(file, "w", encoding="utf-8") as f:
        json.dump(
            [
                {"page_content": d.page_content, "metadata": d.metadata}
                for d in all_docs
            ],
            f,
            default=str,
        )
    return KeywordStore(all_docs)


def load_keyword_store(file):
    with open(file, encoding="utf-8") as f:
        items = json.load(f)
    return KeywordStore(
        [
            Document(page_content=i["page_content"], metadata=i["metadata"])
            for i in items
        ]
    )


def create_chain(vector_store: FAISS = None, event: str = None):
    model = ChatOpenAI(
        model=MODEL,
        base_url=API_BASE,
        api_key=API_KEY,
        temperature=0,
        streaming=True,
        timeout=60,
        max_retries=1,
    )

    # No document loaded: normal chat that only uses the conversation history
    if vector_store is None:
        plain_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a good assistant."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
        ])
        return RunnablePassthrough.assign(
            answer=plain_prompt | model | StrOutputParser()
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a good assistant that handles documents.\n"
            "Context: {context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
    ])
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    retriever_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        (
            "user",
            "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation",
        ),
    ])

    # History-aware retriever: rewrite the question using the chat history, then search
    rewrite_query = retriever_prompt | model | StrOutputParser()

    def history_aware_retrieve(inputs):
        if not inputs.get("chat_history"):
            return retriever.invoke(inputs["input"])
        return retriever.invoke(rewrite_query.invoke(inputs))

    # Stuff documents chain: put the retrieved documents into the prompt
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    stuff_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | model
        | StrOutputParser()
    )

    # Retrieval chain: returns {"input", "chat_history", "context", "answer"}
    retrieval_chain = RunnablePassthrough.assign(
        context=RunnableLambda(history_aware_retrieve)
    ).assign(answer=stuff_chain)
    return retrieval_chain


def process_chat(chain, question, chat_history):
    response = chain.invoke({
        "input": question,
        "chat_history": chat_history,
    })
    return response["answer"]


# ----- Streamlit UI
def stream_chat(chain, question, chat_history):
    for chunk in chain.stream({
        "input": question,
        "chat_history": chat_history,
    }):
        if "answer" in chunk and chunk["answer"]:
            yield chunk["answer"]


st.set_page_config(page_title="Lu Bot", layout="wide")


def apply_professional_dark_blue_theme():
    st.markdown(
        """
        <style>
        /* Main app background */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #080F24 0%, #0B132B 100%);
            color: #F1F5F9;
        }

        /* Top header bar */
        [data-testid="stHeader"] {
            background-color: rgba(8, 15, 36, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #1B2E59;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #0E1836;
            border-right: 1px solid #1E3566;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #E2E8F0;
            letter-spacing: 0.03em;
        }

        /* Main title styling */
        h1 {
            color: #F8FAFC !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            padding-bottom: 0.25rem;
            border-bottom: 2px solid #1E3A8A;
        }

        /* Professional buttons */
        .stButton > button {
            width: 100%;
            background-color: #162955;
            color: #E2E8F0;
            border: 1px solid #2B4C8C;
            border-radius: 8px;
            padding: 0.55rem 1rem;
            font-weight: 500;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background-color: #2563EB;
            border-color: #60A5FA;
            color: #FFFFFF;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        }

        /* Chat message cards */
        [data-testid="stChatMessage"] {
            background-color: #111D3B;
            border: 1px solid #1E3566;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 8px rgba(4, 9, 24, 0.35);
        }

        /* Distinct subtle tint for user messages */
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background-color: #162852;
            border-color: #2B4C8C;
        }

        /* Bottom chat input dock */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background-color: #0B132B !important;
        }
        [data-testid="stChatInput"] {
            background-color: #111D3B !important;
            border: 1px solid #2B4C8C !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 16px rgba(4, 9, 24, 0.45);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25);
        }

        /* Caption text (e.g., Attached PDF badge) */
        [data-testid="stCaptionContainer"] {
            color: #93C5FD !important;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_professional_dark_blue_theme()
st.title("Welcome to Lu Bot")


# ----- Delete the saved document files (Clear conversation, Ctrl+C, closing the tab)
def clear_saved_documents():
    shutil.rmtree(db_file, ignore_errors=True)
    try:
        os.remove(keyword_file)
    except OSError:
        pass


@st.cache_resource(show_spinner=False)
def start_cleanup():
    clear_saved_documents()  # leftovers from a previous run
    atexit.register(clear_saved_documents)  # Ctrl+C / server stops

    def watch_tabs():
        seen_tab = False
        empty_since = None
        while True:
            time.sleep(2)
            try:
                from streamlit.runtime import get_instance

                open_tabs = get_instance()._session_mgr.num_active_sessions()
            except Exception:
                continue
            if open_tabs > 0:
                seen_tab = True
                empty_since = None
            elif seen_tab:
                if empty_since is None:
                    empty_since = time.time()
                elif time.time() - empty_since >= CLOSE_TAB_DELAY:
                    clear_saved_documents()
                    seen_tab = False
                    empty_since = None

    threading.Thread(target=watch_tabs, daemon=True).start()
    return True


start_cleanup()

# Memory: chat_history keeps every question and answer of this conversation
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# What is shown on the screen (includes attached files and notices)
if "display" not in st.session_state:
    st.session_state.display = []

if "chain" not in st.session_state:
    if os.path.exists(db_file):
        st.session_state.chain = create_chain(load_db(db_file))
        st.session_state.doc_mode = "semantic"
    elif os.path.exists(keyword_file):
        st.session_state.chain = create_chain(load_keyword_store(keyword_file))
        st.session_state.doc_mode = "keyword"
    else:
        st.session_state.chain = create_chain(None)
        st.session_state.doc_mode = None


def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        file_path = tmp.name
    try:
        docs = load_pdf_documents(file_path)
    finally:
        os.remove(file_path)
    try:
        split_docs = split_documents_v1(docs)
        vector_store = create_or_append_db(split_docs, db_file)
        st.session_state.doc_mode = "semantic"
    except Exception:
        # No embedding model loaded in LM Studio: use keyword search instead
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        split_docs = splitter.split_documents(docs)
        vector_store = create_or_append_keyword_store(split_docs, keyword_file)
        st.session_state.doc_mode = "keyword"
    st.session_state.chain = create_chain(vector_store)


# Sidebar
with st.sidebar:
    st.header("CHATBOT")
    st.caption("Made by Samichi")
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.session_state.display = []
        st.session_state.chain = create_chain(None)
        st.session_state.doc_mode = None
        clear_saved_documents()
        st.rerun()

# Show the whole conversation
for m in st.session_state.display:
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["content"])
        elif m["content"]:
            st.markdown(m["content"])
        if m.get("file"):
            st.caption(f"Attached: {m['file']}")

# The attach button is inside the message box, on the left side
prompt = st.chat_input("Type your message...", accept_file=True, file_type=["pdf"])
if prompt:
    question = prompt.text
    pdf = prompt.files[0] if prompt.files else None

    with st.chat_message("user"):
        if question:
            st.markdown(question)
        if pdf:
            st.caption(f"Attached: {pdf.name}")
    st.session_state.display.append(
        {"role": "user", "content": question, "file": pdf.name if pdf else None}
    )

    # One assistant bubble: reads the PDF first (if attached), then answers the question
    with st.chat_message("assistant"):
        if pdf:
            with st.spinner("Reading the document..."):
                try:
                    process_pdf(pdf)
                except Exception as e:
                    notice = f"Could not process the document: {e}"
                    st.error(notice)
                    st.session_state.display.append(
                        {"role": "assistant", "content": notice, "error": True}
                    )
                    st.stop()
            if not question:
                notice = "Document is ready. You can ask me about it now."
                st.markdown(notice)
                st.session_state.display.append({"role": "assistant", "content": notice})

        if question:
            failed = False
            try:
                answer = st.write_stream(
                    stream_chat(
                        st.session_state.chain, question, st.session_state.chat_history
                    )
                )
            except Exception as e:
                failed = True
                answer = f"Something went wrong: {e}"
                st.error(answer)
            st.session_state.display.append(
                {"role": "assistant", "content": answer, "error": failed}
            )
            # Save this turn so the next question remembers it (errors are not saved)
            if not failed and answer:
                st.session_state.chat_history.append(HumanMessage(content=question))
                st.session_state.chat_history.append(AIMessage(content=answer))