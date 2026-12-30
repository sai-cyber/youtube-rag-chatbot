🎬 YouTube RAG Chatbot

Ask questions about any YouTube video using AI. Paste a URL, and chat with the video's content — powered by a Retrieval-Augmented Generation (RAG) pipeline built with LangChain, Pinecone, and OpenAI.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-green)
![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-purple)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## What it does

1. Paste any YouTube URL into the sidebar
2. The app fetches the video transcript, splits it into chunks, embeds them using OpenAI, and stores them in Pinecone
3. Ask questions in the chat interface — the app retrieves the most relevant chunks and uses GPT-4o-mini to generate a grounded answer
4. Already-indexed videos load instantly — no re-embedding needed

---

## Architecture

```
YouTube URL
     │
     ▼
Extract transcript          ← youtube-transcript-api
     │
     ▼
Split into chunks           ← RecursiveCharacterTextSplitter (1500 chars, 200 overlap)
     │
     ▼
Embed chunks                ← OpenAI text-embedding-3-small
     │
     ▼
Store in Pinecone           ← Pinecone Serverless (persistent cloud vector store)
     │
     ▼
User asks a question
     │
     ▼
Embed question + retrieve   ← Pinecone similarity search (top 5 chunks)
     │
     ▼
Generate answer             ← GPT-4o-mini via LangChain LCEL chain
     │
     ▼
Display in Streamlit UI
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain (LCEL chains) |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | Pinecone Serverless |
| Transcript | youtube-transcript-api |
| UI | Streamlit |
| Evaluation | RAGAS |

---

## Project Structure

```
youtube-rag-chatbot/
├── app.py                  # Streamlit UI
├── src/
│   ├── config.py           # Environment variables and constants
│   ├── youtube_loader.py   # Transcript fetching and chunking
│   ├── vectorstore.py      # Pinecone connection, upsert, retrieval
│   ├── rag_chain.py        # LangChain RAG chain (LCEL)
│   └── evaluation.py       # Compares chunking and retrieval settings
├── .env.example            # Required environment variables
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- OpenAI API key — [get one here](https://platform.openai.com/api-keys)
- Pinecone account (free tier) — [sign up here](https://www.pinecone.io)

### 1. Clone the repo

```bash
git clone https://github.com/sai-cyber/youtube-rag-chatbot.git
cd youtube-rag-chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=youtube-rag
```

### 5. Create a Pinecone index

In your Pinecone dashboard, create an index with:
- **Name:** `youtube-rag`
- **Type:** dense vector index (not a document schema index)
- **Dimensions:** `1536`
- **Metric:** `cosine`

### 6. Run the app

```bash
python -m streamlit run app.py
```

---

## Usage

1. Paste a YouTube URL in the sidebar (video must have captions/subtitles enabled)
2. Click **Load & Index Video** — first load takes ~30 seconds to embed and index
3. Ask questions in the chat input at the bottom
4. Load a different video anytime with **Clear & load new video**

---

## Example Questions

Using a video about transformers and LLMs:

- *"How does GPT generate text one word at a time?"*
- *"What is temperature in language models?"*
- *"What is the difference between GPT-2 and GPT-3?"*

---

## Known Limitations

- **Auto-generated captions lack punctuation** — YouTube's auto-captions are raw text with no sentence breaks, which can affect the quality of complex or opinion-based answers. A transcript cleaning step (using LLM to add structure) is planned as a future improvement.
- **Videos without captions are not supported** — the app will show an error if no transcript is available.
- **Pinecone free tier** — limited to 1 index and ~100k vectors. Sufficient for portfolio use.

---

## Evaluation

`src/evaluation.py` compares 12 retrieval setups on the questions in `eval/test_set.json`:

| Setting | Values |
|---|---|
| Chunk size | 500, 1000, 1500 characters |
| Overlap | 50, 200 |
| Chunks retrieved | 3, 5 |

Each setup is scored with [RAGAS](https://docs.ragas.io/) (faithfulness, answer correctness, answer relevancy, context precision, context recall). A separate LLM judge marks each answer correct or incorrect against a reference answer.

```bash
python -m src.evaluation                        # full run, uses OpenAI credits
python -m src.evaluation --limit 2 --setups 1   # quick trial
```

Results are written to `eval/results/`.

---

## Future Improvements

- Transcript cleaning using LLM to add punctuation and structure before chunking
- RAGAS evaluation scores displayed in the UI
- Support for multiple videos in a single session
- Chat history export

---

## License

MIT
