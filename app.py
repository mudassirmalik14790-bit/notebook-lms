import json
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from utils import (
    extract_text_from_pdf,
    extract_text_from_txt,
    extract_text_from_url,
    generate_podcast_audio,
    retrieve_relevant_chunks,
)

load_dotenv()

st.set_page_config(page_title="OpenNotebook AI", page_icon="📓", layout="wide")

# --- Session State Initialization ---
if "sources" not in st.session_state:
    # Dict of {source_name: {"active": bool, "chunks": list[dict]}}
    st.session_state.sources = {}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "studio_output" not in st.session_state:
    st.session_state.studio_output = None
if "podcast_bytes" not in st.session_state:
    st.session_state.podcast_bytes = None
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "flashcards" not in st.session_state:
    st.session_state.flashcards = None

# --- Top Header & API Config ---
with st.sidebar:
    st.title("⚙️ Engine Settings")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at console.groq.com",
    )
    model_choice = st.selectbox(
        "Groq Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ],
    )
    if st.button("🗑️ Clear Chat & Studio", use_container_width=True):
        st.session_state.messages = []
        st.session_state.studio_output = None
        st.session_state.podcast_bytes = None
        st.session_state.quiz_data = None
        st.session_state.flashcards = None
        st.rerun()


def get_client():
    if not api_key:
        st.error("Enter your Groq API key in the sidebar first.")
        st.stop()
    return Groq(api_key=api_key)


def get_active_chunks() -> list[dict]:
    active = []
    for src_name, data in st.session_state.sources.items():
        if data["active"]:
            active.extend(data["chunks"])
    return active


def build_context_block(chunks: list[dict]) -> str:
    formatted = []
    for i, c in enumerate(chunks, 1):
        formatted.append(f"[{i}] ({c['source']} - {c['location']}):\n{c['content']}")
    return "\n\n---\n\n".join(formatted)


# ==========================================
# 3-PANEL NOTEBOOKLM LAYOUT
# ==========================================
col_sources, col_chat, col_studio = st.columns([1.1, 2.0, 1.3], gap="medium")

# ------------------------------------------
# PANEL 1: SOURCES (LEFT)
# ------------------------------------------
with col_sources:
    st.subheader("📚 Sources")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.sources:
                with st.spinner(f"Indexing {file.name}..."):
                    if file.name.lower().endswith(".pdf"):
                        chunks = extract_text_from_pdf(file)
                    else:
                        chunks = extract_text_from_txt(file)
                    st.session_state.sources[file.name] = {
                        "active": True,
                        "chunks": chunks,
                    }

    url_input = st.text_input("Add Web URL", placeholder="https://example.com/article")
    if st.button("➕ Add URL", use_container_width=True) and url_input:
        if url_input not in st.session_state.sources:
            try:
                with st.spinner("Fetching webpage..."):
                    chunks = extract_text_from_url(url_input)
                    st.session_state.sources[url_input] = {
                        "active": True,
                        "chunks": chunks,
                    }
            except Exception as e:
                st.error(f"Failed to load URL: {e}")

    st.divider()
    if not st.session_state.sources:
        st.info("Upload documents or add a URL to ground your notebook.")
    else:
        st.caption("Select active sources for AI grounding:")
        for src_name, data in list(st.session_state.sources.items()):
            c1, c2 = st.columns([0.82, 0.18])
            with c1:
                checked = st.checkbox(
                    f"{src_name[:28]} ({len(data['chunks'])} chunks)",
                    value=data["active"],
                    key=f"chk_{src_name}",
                )
                st.session_state.sources[src_name]["active"] = checked
            with c2:
                if st.button("✕", key=f"del_{src_name}"):
                    del st.session_state.sources[src_name]
                    st.rerun()

# ------------------------------------------
# PANEL 2: GROUNDED CHAT (CENTER)
# ------------------------------------------
with col_chat:
    st.subheader("💬 Notebook Chat")
    active_chunks = get_active_chunks()

    chat_container = st.container(height=520)
    with chat_container:
        if not st.session_state.messages:
            st.markdown(
                "Ask anything about your selected sources. Every answer is strictly "
                "grounded in your documents with inline citations."
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    with st.expander("🔍 View Cited Source Passages"):
                        for cit in msg["citations"]:
                            st.caption(f"**{cit['source']} ({cit['location']})**")
                            st.text(cit["content"][:400] + "...")

    user_prompt = st.chat_input("Ask a question grounded in your sources...")
    if user_prompt:
        if not active_chunks:
            st.warning("Please upload and select at least one source on the left.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            client = get_client()
            relevant = retrieve_relevant_chunks(user_prompt, active_chunks, top_k=7)
            context_str = build_context_block(relevant)

            system_prompt = (
                "You are a source-grounded research assistant modeled after NotebookLM. "
                "Answer the user's question USING ONLY the provided source passages below. "
                "Cite your sources inline using bracketed numbers like [1], [2]. "
                "If the answer is not contained in the sources, explicitly state that the "
                "provided sources do not contain that information. Do not hallucinate.\n\n"
                f"SOURCES:\n{context_str}"
            )

            with chat_container:
                with st.chat_message("user"):
                    st.markdown(user_prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Synthesizing grounded answer..."):
                        response = client.chat.completions.create(
                            model=model_choice,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=0.2,
                        )
                        answer = response.choices[0].message.content
                        st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "citations": relevant,
            })
            st.rerun()

# ------------------------------------------
# PANEL 3: STUDIO (RIGHT)
# ------------------------------------------
with col_studio:
    st.subheader("🎛️ Studio")
    st.caption("Transform your sources into study & audio formats")

    b1, b2 = st.columns(2)
    gen_guide = b1.button("📝 Study Guide", use_container_width=True)
    gen_brief = b2.button("📋 Briefing Doc", use_container_width=True)

    b3, b4 = st.columns(2)
    gen_cards = b3.button("🗂️ Flashcards", use_container_width=True)
    gen_quiz = b4.button("❓ Practice Quiz", use_container_width=True)

    gen_audio = st.button("🎙️ Generate Audio Overview (Podcast)", type="primary", use_container_width=True)

    if any([gen_guide, gen_brief, gen_cards, gen_quiz, gen_audio]):
        active_chunks = get_active_chunks()
        if not active_chunks:
            st.warning("Select at least one active source first.")
        else:
            client = get_client()
            context_str = build_context_block(active_chunks[:12])

            if gen_guide or gen_brief:
                mode = "comprehensive Study Guide with key concepts, definitions, and review questions" if gen_guide else "executive Briefing Document with key takeaways, themes, and critical facts"
                with st.spinner(f"Creating {mode.split()[1]}..."):
                    res = client.chat.completions.create(
                        model=model_choice,
                        messages=[
                            {"role": "system", "content": f"Create a well-structured {mode} based ONLY on these sources:\n\n{context_str}"},
                            {"role": "user", "content": "Generate the document in clean Markdown."},
                        ],
                        temperature=0.3,
                    )
                    st.session_state.studio_output = res.choices[0].message.content

            elif gen_cards:
                with st.spinner("Generating Flashcards..."):
                    res = client.chat.completions.create(
                        model=model_choice,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Generate 6 study flashcards from the sources below. "
                                    "Return ONLY valid JSON as a list of objects: "
                                    '[{"front": "question/term", "back": "concise answer"}].\n\n'
                                    f"{context_str}"
                                ),
                            },
                            {"role": "user", "content": "Generate JSON flashcards."},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.3,
                    )
                    raw = json.loads(res.choices[0].message.content)
                    cards = raw if isinstance(raw, list) else next((v for v in raw.values() if isinstance(v, list)), [])
                    st.session_state.flashcards = cards

            elif gen_quiz:
                with st.spinner("Building Interactive Quiz..."):
                    res = client.chat.completions.create(
                        model=model_choice,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Create a 5-question multiple choice quiz from the sources. "
                                    "Return ONLY valid JSON with key 'questions' containing a list of objects: "
                                    '{"q": "question", "options": ["A", "B", "C", "D"], "answer": "exact matching option string", "explanation": "why"}.\n\n'
                                    f"{context_str}"
                                ),
                            },
                            {"role": "user", "content": "Generate quiz JSON."},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.3,
                    )
                    data = json.loads(res.choices[0].message.content)
                    st.session_state.quiz_data = data.get("questions", [])

            elif gen_audio:
                with st.spinner("Writing podcast script & synthesizing two-host audio..."):
                    script_res = client.chat.completions.create(
                        model=model_choice,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Write an engaging, natural 2-minute podcast dialogue between HOST_A and HOST_B "
                                    "discussing the key insights from these sources. "
                                    "Format EVERY line strictly as:\nHOST_A: <dialogue>\nHOST_B: <dialogue>\n"
                                    "Do not include stage directions or markdown.\n\n"
                                    f"{context_str}"
                                ),
                            },
                            {"role": "user", "content": "Generate the Audio Overview script."},
                        ],
                        temperature=0.6,
                    )
                    script_text = script_res.choices[0].message.content
                    st.session_state.studio_output = f"### 🎙️ Podcast Transcript\n\n{script_text}"
                    st.session_state.podcast_bytes = generate_podcast_audio(script_text)

    # --- Render Active Studio Artifacts ---
    if st.session_state.podcast_bytes:
        st.markdown("#### 🎧 Audio Overview")
        st.audio(st.session_state.podcast_bytes, format="audio/mp3")

    if st.session_state.flashcards:
        st.markdown("#### 🗂️ Flashcards")
        for idx, card in enumerate(st.session_state.flashcards, 1):
            with st.expander(f"Card {idx}: {card.get('front', '')}"):
                st.write(card.get("back", ""))

    if st.session_state.quiz_data:
        st.markdown("#### ❓ Knowledge Check")
        for idx, item in enumerate(st.session_state.quiz_data):
            st.markdown(f"**{idx + 1}. {item['q']}**")
            choice = st.radio(
                "Select answer:",
                item["options"],
                key=f"quiz_{idx}",
                index=None,
                label_visibility="collapsed",
            )
            if choice:
                if choice == item["answer"]:
                    st.success(f"Correct! {item.get('explanation', '')}")
                else:
                    st.error(f"Incorrect. Correct answer: **{item['answer']}**. {item.get('explanation', '')}")

    if st.session_state.studio_output:
        st.markdown("---")
        st.markdown(st.session_state.studio_output)
