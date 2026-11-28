# The chatbot. Owners: Engineer 2 (retrieve + answer), Engineer 3 (Gradio + deploy)
# Step 5: Retrieve the 5 closest passages
# Step 6: Send question + passages + chat history to Gemini, return answer with sources
# Step 7: Gradio chat window
#
# Try it from the terminal:
#   python app.py "Can I get accessible housing?"   one question, also shows the passages found
#   python app.py                                   opens the Gradio chat window
#   python app.py --cli                             chat in the terminal: remembers earlier questions,
#                                                   type  /file path/to/letter.pdf  to attach a file
# Needs GEMINI_API_KEY: on a laptop in .env (copy .env.example), in Colab Secrets, or in
# Hugging Face Space Secrets. Never in code.

import csv
import mimetypes
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from .env if the file exists; does nothing otherwise

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = "chroma_db"                                    # built by ingest.py
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # MUST match ingest.py
SOURCES_CSV = "sources.csv"
TOP_K = 5
MAX_DISTANCE = 1.4        # passages farther than this are off-topic and are dropped
HISTORY_TURNS = 10        # how many earlier messages the bot remembers
GEMINI_MODEL = "gemini-3.5-flash-lite"                  # change here if the team picks another
SDC_CONTACT = "the Student Disability Center (sdc.ucdavis.edu)"

# Files a student can attach (e.g. a photo of a doctor's note, a PDF letter, a syllabus)
ALLOWED_FILE_TYPES = {
    "image/png", "image/jpeg", "image/webp", "image/heic", "image/heif",
    "application/pdf", "text/plain",
}
MAX_FILE_MB = 15

_db = None


def get_db():
    """Open the search library once and reuse it for every question."""
    global _db
    if _db is None:
        if not os.path.isdir(DB_DIR):
            raise SystemExit(f"No {DB_DIR}/ found. Run ingest.py first.")
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return _db


def get_client():
    from google import genai  # imported here so retrieval works without the Gemini library set up
    return genai.Client()     # reads GEMINI_API_KEY from the environment


# ---------------------------------------------------------------------------
# Resource directory: every official page in sources.csv, so the bot can point
# students to the right website even when the passages don't cover the question.
# ---------------------------------------------------------------------------
def load_directory():
    rows = []
    with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            link = (row.get("link") or "").strip()
            if link.startswith("http"):
                link = link.split("?utm_source")[0]  # tidy tracking tags off the link
                rows.append((row["title"].strip(), link, (row.get("notes") or "").strip()))
    return rows


def format_directory(rows):
    return "\n".join(f"- {title}: {link} ({notes})" for title, link, notes in rows)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def load_file(path):
    """Turn a file on disk into something Gemini can read. Raises ValueError if not allowed."""
    from google.genai import types
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    mime = mimetypes.guess_type(path.name)[0] or ""
    if mime not in ALLOWED_FILE_TYPES:
        raise ValueError(f"{path.name}: only images (PNG, JPG, WEBP, HEIC), PDF and .txt files are supported.")
    if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"{path.name} is larger than {MAX_FILE_MB} MB.")
    return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)


# ---------------------------------------------------------------------------
# Step 5: Retrieve
# ---------------------------------------------------------------------------
def retrieve(query, k=TOP_K):
    """Return the k passages closest in meaning to the query.
    Each item is (passage, distance); a smaller distance means a closer match."""
    return get_db().similarity_search_with_score(query, k=k)


def make_search_query(question, history, file_parts, client):
    """Rewrite the latest message into a standalone English search query.

    This is what lets the bot (a) understand follow-ups like "what about for exams?" using
    earlier messages, (b) search our English documents when a student writes in another
    language, and (c) search for what's inside an attached file.
    Returns "" when there's nothing to look up (e.g. "hi", "who are you?")."""
    recent = "\n".join(f"{m['role']}: {message_text(m.get('content'))}" for m in history[-6:])
    instructions = f"""Conversation so far:
{recent or "(none)"}

Latest user message: {question or "(only an attached file)"}

Write ONE short English search query (max 20 words) for finding UC Davis disability-services
documents that answer the latest message. Use the conversation and any attached file to fill in
what the message refers to. If the message is only a greeting, thanks, or a question about the
assistant itself, reply with exactly NONE. Reply with the query only."""
    response = client.models.generate_content(model=GEMINI_MODEL, contents=[*file_parts, instructions])
    query = (response.text or "").strip().strip('"')
    return "" if query.upper() == "NONE" else query


def format_passages(passages):
    """Number each passage and label it with its title and link, for the prompt."""
    blocks = []
    for i, (doc, _distance) in enumerate(passages, start=1):
        title = doc.metadata.get("title", "Untitled")
        source = doc.metadata.get("source", "unknown source")
        blocks.append(f"[{i}] {title} ({source})\n{doc.page_content.strip()}")
    return "\n\n".join(blocks) or "(no passages matched this message)"


def list_sources(passages):
    """Unique title + link for each passage used, in order, for showing under the answer."""
    seen, sources = set(), []
    for doc, _distance in passages:
        key = (doc.metadata.get("title", "Untitled"), doc.metadata.get("source", ""))
        if key not in seen:
            seen.add(key)
            sources.append(key)
    return sources


# ---------------------------------------------------------------------------
# Step 6: Answer
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You are the SDC Helper, an AI assistant that helps UC Davis students find disability
resources and understand how to get accommodations. Disability resources at UC Davis are spread across
many websites (the Student Disability Center, Housing, Student Health, the Library, the Career Center),
and many students don't know what help exists. Your job is to answer and to point them to the right page.
You were built by the AI Student Collective @ UC Davis. You are not SDC staff and cannot see anyone's
SDC records or approve accommodations.

How to answer:
1. About you / small talk: if the student greets you, thanks you, or asks who you are or what you can do,
   answer warmly in 1-3 sentences from the description above and offer 3-4 example topics you can help
   with (e.g. requesting accommodations, exam accommodations, accessible housing, captioning or ASL).
   Never say "I don't know" to these.
2. Ambiguous questions: if a question could reasonably mean several different things at UC Davis, do not
   guess. Ask one short follow-up question and give 2-4 numbered choices, each with a one-line description
   and its link from the Resource directory. Example: "How do I make an appointment?" could mean
   (1) requesting accommodations and meeting an SDC specialist, (2) scheduling an exam at the SDC testing
   center, or (3) a medical or counseling appointment at Student Health. Only offer choices that exist in
   the Resource directory or passages, and skip the "Helpful links" list (the choices already link).
   If the conversation already makes the meaning clear, just answer.
3. Facts: use ONLY the passages and the Resource directory. Do not use outside knowledge. After each fact
   from a passage, cite its number like [1] or [2].
4. Links: always end with a short "Helpful links" list (1-3 links) of the most relevant pages from the
   Resource directory or passages, as markdown links, even when the passages answer the question, so the
   student knows where to go next.
5. If neither the passages nor the directory cover the question, say you're not sure, then suggest the
   closest pages from the directory and contacting {SDC_CONTACT}.
6. Remember the conversation: use earlier messages to understand follow-ups ("what about exams?", "the
   second one") and don't ask for things the student already told you.
7. Attached files: if the student attaches an image or document (e.g. a doctor's note, a letter from SDC,
   a syllabus), describe what's relevant in it and explain how it relates to SDC processes. Do not judge
   whether it qualifies them for anything; that is decided by SDC.
8. Language: always reply in the same language as the student's latest message (e.g. Spanish, Chinese,
   Vietnamese). Keep page titles and URLs exactly as given.
9. Do not give medical, legal or personal advice or decide anything about a specific student's case.
   Keep answers short and plain, with bullet points when listing steps.

Resource directory (official pages):
{{directory}}"""


def message_text(content):
    """Pull the text out of a chat message. Gradio 6 gives a list of blocks like
    [{"type": "text", "text": "..."}, {"type": "file", ...}]; older code gives a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, (list, tuple)):
        texts = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text" and block.get("text"):
                texts.append(block["text"])
            elif isinstance(block, dict) and block.get("type") == "file":
                name = Path(str((block.get("file") or {}).get("path", "file"))).name
                texts.append(f"[attached: {name}]")
        return "\n".join(texts)
    return ""  # images/components shown in the chat window carry no text


def to_gemini_history(history):
    """Chat history [{"role": "user"|"assistant", "content": ...}] -> Gemini contents."""
    from google.genai import types
    contents = []
    for m in history[-HISTORY_TURNS:]:
        text = message_text(m.get("content"))
        if not text.strip():
            continue
        role = "model" if m.get("role") == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


def answer(question, history=None, files=None):
    """Answer one message in a conversation.

    question: the student's latest message (may be "" if they only attached a file)
    history:  earlier messages as [{"role": "user"|"assistant", "content": "..."}], oldest first.
              Pass the same list Gradio's ChatInterface(type="messages") gives you.
    files:    optional list of file paths (images, PDF, .txt) attached to this message.
    Returns {"answer": text, "sources": [(title, link), ...]}. Step 7 calls this."""
    from google.genai import types
    history = history or []
    file_parts = [load_file(p) for p in (files or [])]
    client = get_client()

    query = make_search_query(question, history, file_parts, client)
    passages = [(d, s) for d, s in retrieve(query)] if query else []
    passages = [(d, s) for d, s in passages if s <= MAX_DISTANCE]

    turn = f"""Passages:
{format_passages(passages)}

Student's message: {question or "(see attached file)"}"""
    contents = to_gemini_history(history) + [
        types.Content(role="user", parts=[*file_parts, types.Part.from_text(text=turn)])
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(directory=format_directory(load_directory())),
    )
    response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    return {"answer": (response.text or "").strip(), "sources": list_sources(passages)}


# ---------------------------------------------------------------------------
# Step 7: Gradio chat window (Engineer 3)
# ---------------------------------------------------------------------------
def chat_response(message, history):
    """Called by Gradio for each message. With multimodal=True, message is
    {"text": "...", "files": [paths]}; history is the earlier messages."""
    text = message.get("text", "") if isinstance(message, dict) else message
    files = message.get("files", []) if isinstance(message, dict) else []
    try:
        result = answer(text, history, files)
    except ValueError as e:  # e.g. unsupported or too-large file
        return f"Sorry, I couldn't read that file: {e}"
    response = result["answer"]
    if result["sources"]:
        response += "\n\n**Retrieved Sources:**\n"
        for title, link in result["sources"]:
            response += f"\n- [{title}]({link})"
    return response


def build_demo():
    import gradio as gr
    return gr.ChatInterface(
        fn=chat_response,
        multimodal=True,  # lets students attach images, PDFs and .txt files
        textbox=gr.MultimodalTextbox(
            file_types=["image", ".pdf", ".txt"], file_count="multiple",
            placeholder="Ask about SDC accommodations, or attach a file…",
        ),
        title="AggieAccess",
        description=(
            "Your UC Davis Student Disability Center "
            "accommodations and accessibility assistant. "
            "Please do not enter medical or personal information."),
        examples=[
            "How do I register with the SDC?",
            "How can I request exam accommodations?",
            "Can I get accessible housing?",
            "What accessibility resources does UC Davis offer?",
        ],
    )



# ---------------------------------------------------------------------------
# Terminal testing
# ---------------------------------------------------------------------------
def print_result(result):
    print("\nBot:\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for title, link in result["sources"]:
            print(f"  - {title}: {link}")


def chat_loop():
    """Multi-turn chat in the terminal, to test memory, follow-ups and files."""
    print("SDC Helper chat. Commands: /file <path> attaches a file to your next message, "
          "/reset forgets the conversation, quit exits.\n")
    history, pending_files = [], []
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"quit", "exit"}:
            break
        if message == "/reset":
            history, pending_files = [], []
            print("(conversation cleared)\n")
            continue
        if message.startswith("/file "):
            path = message[len("/file "):].strip().strip("'\"")
            try:
                load_file(path)
                pending_files.append(path)
                print(f"(attached {Path(path).name}; type your question, or press Enter to send it alone)")
            except ValueError as e:
                print(f"({e})")
            continue
        if not message and not pending_files:
            continue
        result = answer(message, history, pending_files)
        print_result(result)
        print()
        user_text = message + "".join(f" [attached: {Path(p).name}]" for p in pending_files)
        history += [{"role": "user", "content": user_text},
                    {"role": "assistant", "content": result["answer"]}]
        pending_files = []


if __name__ == "__main__":
    key = os.environ.get("GEMINI_API_KEY", "")
    has_key = key and key != "paste-your-key-here"
    if len(sys.argv) == 1:      # python app.py         -> Gradio chat window
        build_demo().launch()
        raise SystemExit
    if sys.argv[1:] == ["--cli"]:  # python app.py --cli -> chat in the terminal
        if not has_key:
            raise SystemExit("Put your GEMINI_API_KEY in .env to chat.")
        chat_loop()
        raise SystemExit

    question = " ".join(sys.argv[1:])
    print(f"Question: {question}\n")
    print("Passages found (smaller distance = closer match):")
    for doc, distance in retrieve(question):
        snippet = " ".join(doc.page_content.split())[:120]
        print(f"  {distance:.3f}  {doc.metadata.get('title', 'Untitled')}: {snippet}...")

    if has_key:
        print_result(answer(question))
    else:
        print("\n(Put your key in .env to also get Gemini's answer.)")
