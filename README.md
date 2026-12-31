# 📚 Notes/PDF Q&A Chatbot (RAG Project)

**[🚀 Live Demo](https://rag-notes-chatbot-ajit.streamlit.app/)**

Upload your PDFs or notes and ask questions about them. The bot answers only from your documents, which reduces hallucination. Bring your own free Gemini API key, upload a file, and ask.

## How It Works (RAG Pipeline)

1. **Load**: Extracts raw text from PDF/text files
2. **Chunk**: Splits long text into smaller overlapping pieces (500 characters, 50 overlap)
3. **Embed**: Converts each chunk into a number vector using `all-MiniLM-L6-v2` (local model, free)
4. **Retrieve**: When a question comes in, finds the most relevant chunks (cosine similarity)
5. **Generate**: Sends the relevant chunks and the question to Gemini (`gemini-2.5-flash-lite`), which answers based on those chunks and cites the source file

If the answer is not in your documents, the bot says so instead of making one up.

## Setup (Up and Running in 5 Minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
