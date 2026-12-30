import streamlit as st
from src.youtube_loader import get_chunks, extract_video_id
from src.vectorstore import upsert_chunks, get_retriever, is_video_indexed
from src.rag_chain import get_rag_chain


st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="▶",
    layout="wide"
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stChatMessage { border-radius: 12px; }
    .video-badge {
        background: #1a1a2e;
        color: #e94560;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.78rem;
        font-family: monospace;
        word-break: break-all;
    }
    .status-ready {
        color: #00b894;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-empty {
        color: #636e72;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# session states

if "messages" not in st.session_state:
    st.session_state.messages = []
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chain" not in st.session_state:
    st.session_state.chain = None


with st.sidebar:
    st.title("▶️ YouTube RAG")
    st.caption("Chat with any YouTube video")
    st.divider()

    st.subheader("Load a video")
    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )

    load_button = st.button("Load & Index Video", use_container_width=True, type="primary")

    if load_button and url_input:
        try:
            video_id = extract_video_id(url_input)

            if is_video_indexed(video_id):
                st.success("Already indexed — loading instantly")
                st.session_state.video_id = video_id
                retriever = get_retriever(video_id)
                st.session_state.retriever = retriever
                st.session_state.chain = get_rag_chain(retriever)
                st.session_state.messages = []
            else:
                with st.spinner("Fetching transcript and indexing..."):
                    chunks = get_chunks(url_input)
                    upsert_chunks(chunks)
                    retriever = get_retriever(video_id)
                    st.session_state.video_id = video_id
                    st.session_state.retriever = retriever
                    st.session_state.chain = get_rag_chain(retriever)
                    st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks")

        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")

    st.divider()
    st.subheader("Currently loaded")

    if st.session_state.video_id:
        st.markdown(
            f'<div class="video-badge">▶ {st.session_state.video_id}</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<p class="status-ready">✓ Ready to answer questions</p>',
            unsafe_allow_html=True
        )
        if st.button("Clear & load new video", use_container_width=True):
            st.session_state.messages = []
            st.session_state.video_id = None
            st.session_state.retriever = None
            st.session_state.chain = None
            st.rerun()
    else:
        st.markdown(
            '<p class="status-empty">No video loaded yet</p>',
            unsafe_allow_html=True
        )


st.title("Chat with a YouTube Video")

if not st.session_state.video_id:
    st.info("Paste a YouTube URL in the sidebar and click **Load & Index Video** to get started.")
else:
    st.caption(f"Asking questions about: `{st.session_state.video_id}`")

    # Render chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if question := st.chat_input("Ask something about the video..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.chain.invoke(question)
                    st.markdown(answer)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                except Exception as e:
                    error_msg = f"Error generating answer: {str(e)}"
                    st.error(error_msg)