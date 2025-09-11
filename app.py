import streamlit as st
import os
import sys
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.llm import get_chatgroq_model
from utils.search import web_search
from models.embeddings import embed_and_retrieve
from models.ipc_embeddings import load_ipc_dataset, retrieve_ipc, retrieve_legal


# ----------------------------
# Chat Logic with RAG + IPC + Legal (web search fallback)
# ----------------------------
def get_chat_response(chat_model, user_query, system_prompt):
    try:
        rag_context, ipc_context = "", ""

        # Step 1: Retrieve from local documents (RAG)
        if user_query.strip():
            rag_context = embed_and_retrieve(user_query)

        # Step 2: Retrieve from IPC / Legal datasets
        if user_query.strip():
            ipc_context = retrieve_ipc(user_query)
            legal_context = retrieve_legal(user_query)  # fine-tuned legal embeddings
            if legal_context:
                ipc_context += f"\n⚖️ Legal Dataset:\n{legal_context}"

        # Step 3: Build full prompt with only RAG + IPC + Legal
        full_context = ""
        if rag_context:
            full_context += f"\n📂 Document Context:\n{rag_context}"
        if ipc_context:
            full_context += f"\n📜 IPC / Legal Reference:\n{ipc_context}"

        full_prompt = f"{system_prompt}\n\nContext:\n{full_context}" if full_context else system_prompt

        # Step 4: First response attempt (Groq + context) – NO past chat history
        response = chat_model.invoke([
            SystemMessage(content=full_prompt),
            HumanMessage(content=user_query)
        ])
        response_text = response.content.strip()

        # Step 5: Web search fallback ONLY if model fails
        if not response_text or response_text.lower() in ["i don't know", "not sure", "unknown"]:
            search_results = web_search(user_query)
            search_context = "\n".join(search_results)
            fallback_prompt = f"{system_prompt}\n\n🌐 Web Search:\n{search_context}"
            response = chat_model.invoke([
                SystemMessage(content=fallback_prompt),
                HumanMessage(content=user_query)
            ])
            response_text = response.content.strip()

        return response_text

    except Exception as e:
        return f"Error getting response: {str(e)}"


# ----------------------------
# Pages
# ----------------------------
def instructions_page():
    st.title("The Chatbot Blueprint")
    st.markdown("""
        1. Upload your knowledge base documents in the sidebar.  
        2. Ask questions in chat — bot will first use your docs, IPC dataset, and legal embeddings.  
        3. If those don’t have the answer, bot will try web search as a fallback.  
    """)


def chat_page():
    st.markdown("<h1>🤖 Counselly</h1>", unsafe_allow_html=True)
    # Subtitle in smaller font
    st.markdown("<h4 style='color: gray;'>Legal++</h4>", unsafe_allow_html=True)

    st.caption(f"📝 Response Mode: {st.session_state.response_mode}")

    # Build system prompt
    if st.session_state.response_mode == "Concise":
        system_prompt = "You are a helpful assistant. Keep answers short and summarized."
    else:
        system_prompt = "You are a helpful assistant. Provide expanded, detailed explanations."

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Load IPC dataset once
    if "ipc_loaded" not in st.session_state:
        load_ipc_dataset("data/ipc_sections.csv")
        st.session_state.ipc_loaded = True

    chat_model = get_chatgroq_model()

    # Display chat history (for user only)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Getting response..."):
                response = get_chat_response(chat_model, prompt, system_prompt)
                st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})


# ----------------------------
# Streamlit Main
# ----------------------------
def main():
    st.set_page_config(
        page_title="LangChain ChatBot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Sidebar navigation
    with st.sidebar:
        st.title("Navigation")
        page = st.radio("Go to:", ["Chat", "Instructions"], index=0)

        response_mode = st.radio(
            "Response Mode:",
            ["Concise", "Detailed"],
            index=0,
            help="Choose how you want the AI to respond."
        )
        st.session_state.response_mode = response_mode

        st.divider()
        st.subheader("📂 Upload Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDFs, TXTs, CSVs, XLSX, or DOCX",
            type=["pdf", "txt", "csv", "xlsx", "docx"],
            accept_multiple_files=True
        )

        if uploaded_files:
            from models.embeddings import add_documents
            add_documents(uploaded_files)
            st.success(f"✅ {len(uploaded_files)} documents added to knowledge base!")

        if page == "Chat":
            st.divider()
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    # Page routing
    if page == "Instructions":
        instructions_page()
    else:
        chat_page()


if __name__ == "__main__":
    main()
