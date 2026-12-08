import asyncio
import io
import os
import re
import tempfile
import edge_tts
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file) -> list[dict]:
    """Extracts text page-by-page so we can cite exact page numbers."""
    reader = PdfReader(uploaded_file)
    chunks = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            chunks.append({
                "source": uploaded_file.name,
                "location": f"Page {i + 1}",
                "content": text.strip(),
            })
    return chunks


def extract_text_from_txt(uploaded_file) -> list[dict]:
    """Splits plain text or markdown files into paragraph chunks."""
    raw = uploaded_file.read().decode("utf-8", errors="ignore")
    paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
    chunks = []
    for i, para in enumerate(paragraphs):
        chunks.append({
            "source": uploaded_file.name,
            "location": f"Section {i + 1}",
            "content": para,
        })
    return chunks


def extract_text_from_url(url: str) -> list[dict]:
    """Scrapes readable text from a webpage."""
    resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines() if len(line.strip()) > 40]
    text = "\n".join(lines[:150])  # Cap length for context efficiency
    return [{
        "source": url,
        "location": "Web Extract",
        "content": text,
    }]


def retrieve_relevant_chunks(query: str, chunks: list[dict], top_k: int = 8) -> list[dict]:
    """Lightweight keyword + overlap ranker (zero heavy vector DB dependencies)."""
    if not chunks:
        return []
    query_terms = set(re.findall(r"\w+", query.lower()))
    scored = []
    for idx, chunk in enumerate(chunks):
        words = re.findall(r"\w+", chunk["content"].lower())
        if not words:
            continue
        overlap = sum(1 for w in words if w in query_terms)
        score = overlap / (len(words) ** 0.5)
        scored.append((score, idx, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    # Always include a baseline of top chunks even if query is broad (e.g., "summarize")
    selected = [item[2] for item in scored[:top_k]]
    return selected if selected else chunks[:top_k]


async def _synthesize_dialogue(script_lines: list[tuple[str, str]], output_path: str):
    """Generates a two-host MP3 podcast using Microsoft Edge neural voices."""
    voice_map = {
        "HOST_A": "en-US-AndrewNeural",  # Analytical co-host
        "HOST_B": "en-US-AvaNeural",     # Curious, energetic co-host
    }
    combined_audio = bytearray()
    for speaker, line in script_lines:
        voice = voice_map.get(speaker, "en-US-AndrewNeural")
        communicate = edge_tts.Communicate(line, voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                combined_audio.extend(chunk["data"])
    with open(output_path, "wb") as f:
        f.write(combined_audio)


def generate_podcast_audio(script_text: str) -> bytes:
    """Parses HOST_A / HOST_B dialogue lines and returns MP3 bytes."""
    lines = []
    for raw_line in script_text.splitlines():
        raw_line = raw_line.strip()
        if raw_line.startswith("HOST_A:"):
            lines.append(("HOST_A", raw_line.replace("HOST_A:", "").strip()))
        elif raw_line.startswith("HOST_B:"):
            lines.append(("HOST_B", raw_line.replace("HOST_B:", "").strip()))

    if not lines:
        lines = [("HOST_A", script_text[:1500])]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp_path = tmp.name

    try:
        asyncio.run(_synthesize_dialogue(lines, tmp_path))
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
