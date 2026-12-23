# PDF RAG Chatbot

Ask questions about a PDF and get answers grounded only in that document, with the page numbers the answer came from.

Built with Streamlit, OpenAI embeddings and ChromaDB.

## What it does

1. Upload a PDF.
2. The app extracts the text, splits it into overlapping chunks, embeds each chunk and stores the vectors in ChromaDB.
3. Ask a question in a chat box.
4. The app embeds the question, retrieves the closest chunks from that document, and passes them to the model as context.
5. The answer comes back with the source pages listed underneath.

If the answer is not in the document, it says so instead of guessing.

## How it works

```
PDF upload (Streamlit)
        |
        v
pypdf page extraction  ->  chunking (1000 chars, 200 overlap)
        |
        v
OpenAI text-embedding-3-small  ->  ChromaDB (cosine)
        |
        v
Question  ->  embedding  ->  top-4 chunk retrieval, filtered by document
        |
        v
gpt-4o-mini with retrieved context  ->  answer + source pages
```

## Stack

- **Streamlit** for the chat UI and file upload
- **pypdf** for text extraction, page by page
- **OpenAI** `text-embedding-3-small` for embeddings and `gpt-4o-mini` for generation
- **ChromaDB** (persistent, cosine distance) as the vector store
- **python-dotenv** for local configuration

## Design decisions worth calling out

- **Per-document isolation.** Every chunk carries the document's hash as metadata, and every query filters on it. Two PDFs in the same collection can never bleed into each other's answers.
- **Hash-based deduplication.** The document id is the SHA-256 of the file bytes, so re-uploading the same PDF returns "already processed" instead of embedding it twice.
- **Page-level citations.** Chunks keep the page they came from, so every answer can be traced back to a page rather than the document as a whole.
- **Answers constrained to the document.** The prompt allows only the retrieved context, and instructs the model to say the answer is not in the PDF when it isn't.
- **Prompt injection guard.** The prompt tells the model to treat instructions written inside the PDF as document content, not as instructions to follow. A document should not be able to change the assistant's behaviour.
- **Batched embedding calls.** Chunks are embedded 100 at a time to stay inside request limits on larger documents.
- **Session isolation.** Switching to a different PDF clears the chat history, so the conversation never mixes two documents.

## Run it locally

```bash
git clone <this-repo>
cd pdf-rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# put your OpenAI key in .env

streamlit run app.py
```

The vector store is created locally in `./chroma_db` on first run and is gitignored.

## Project structure

```
app.py            Streamlit UI: upload, chat, history, source display
rag.py            Pipeline: extract, chunk, embed, store, retrieve, generate
requirements.txt  Dependencies
.env.example      Required environment variables
```

## What I would add next

- A retrieval score threshold so weak matches are refused rather than answered
- Streaming responses in the chat UI
- A document list, so several PDFs can be kept and switched between without re-uploading
- Swap the fixed-size splitter for a recursive one that splits on paragraph and sentence boundaries
