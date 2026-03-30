# KnowledgeBase AI

An AI-powered internal knowledge discovery tool built to help teams quickly find and synthesize information from company documentation. This prototype uses a Retrieval-Augmented Generation (RAG) pipeline to fetch relevant document chunks and generate grounded, cited answers using Google's Gemini 2.5 Flash model.

## Features

- **Local Encodings:** Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to generate text embeddings locally, ensuring speed and reducing API costs.
- **Fast Vector Search:** Implements FAISS for lightning-fast, in-memory nearest-neighbor similarity search.
- **Grounded AI Answers:** Uses `google-genai` and the **Gemini 2.5 Flash** model to synthesize answers based *strictly* on the retrieved context, minimizing hallucinations.
- **Source Attribution:** Every AI-generated response includes a breakdown of the specific document chunks used to form the answer, complete with relevance scores.
- **Graceful Fallback:** If no Gemini API key is provided (or if API quotas are exhausted), the application gracefully falls back to displaying the raw, top-ranked retrieved text chunks.
- **Drag-and-Drop UI:** A clean, intuitive web interface built with Streamlit for uploading `.txt` and `.md` files.

## Tech Stack

- **Frontend & Backend Structure:** [Streamlit](https://streamlit.io/)
- **Embeddings:** [SentenceTransformers](https://sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector Database:** [FAISS CPU](https://github.com/facebookresearch/faiss)
- **Mathematical Operations:** [NumPy](https://numpy.org/)
- **LLM Synthesis:** [Google GenAI SDK](https://github.com/googleapis/python-genai) (`gemini-2.5-flash-preview-04-17`)

## Project Structure

```text
├── .streamlit/
│   └── config.toml         # Streamlit configuration (disables file watcher)
├── sample_docs/            # Pre-loaded sample txt files for the demo
├── .env.example            # Template for environment variables
├── app.py                  # Main Streamlit application and RAG pipeline loging
├── requirements.txt        # Python dependencies
└── README.md               # You are here
```

## Setup Instructions

### 1. Prerequisites
- Python 3.10 or higher.
- A virtual environment is highly recommended.

### 2. Installation
Clone the repository and install the dependencies:

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install the required packages
pip install -r requirements.txt
```

### 3. Configuration
The application requires a Google Gemini API key to synthesize natural language answers via the LLM. 

1. Create a `.env` file in the root directory (you can copy `.env.example`).
2. Add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```
*(Note: If you do not provide an API key, the app will still function in "Fallback Mode" by performing semantic search and returning the most relevant document chunks.)*

### 4. Running the Application
Launch the Streamlit server:

```bash
streamlit run app.py
```
The application will be accessible in your web browser, typically at `http://localhost:8501`. 

On the first run, the system will download the embedding model (approx 80MB). Subsequent runs will load near-instantly.

## Usage

1. **Ask Questions:** Use the chat interface to ask questions about the pre-loaded sample documents (e.g., Q4 Retrospective, Remote Work Policy).
2. **View Sources:** Click the "Sources" dropdown under the AI's response to see exactly which documents and text chunks were used to generate the answer.
3. **Upload Documents:** Use the sidebar to upload new `.txt` or `.md` files. The system will automatically chunk, embed, and index them for immediate querying.

## How the RAG Pipeline Works
1. **Ingestion:** Text files are read and split into overlapping chunks (400 characters, 80 character overlap).
2. **Embedding:** The chunks are passed through the local `all-MiniLM-L6-v2` model to create dense vector representations.
3. **Indexing:** These vectors are grouped and indexed using an in-memory FAISS `IndexFlatIP`.
4. **Retrieval:** When a user asks a question, the query is embedded using the exact same model, and FAISS fetches the Top-5 most semantically similar chunks.
5. **Synthesis:** The top chunks are formatted into a rigid prompt and sent to Gemini, which reads the context and returns a consolidated, cited answer.
