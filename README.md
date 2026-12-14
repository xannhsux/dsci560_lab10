# FAISS RAG Chatbot

![Build status placeholder](https://img.shields.io/badge/build-not_configured-lightgrey)
![License placeholder](https://img.shields.io/badge/license-not_specified-lightgrey)
![Version placeholder](https://img.shields.io/badge/version-unreleased-blue)

Ask questions about uploaded PDFs using FAISS similarity search and a conversational retrieval-augmented generation (RAG) pipeline.

## Overview

This project helps users find information across PDF documents through a conversational interface. It extracts document text, creates a searchable vector index, and retrieves relevant passages to support model-generated answers.

The repository contains two separate applications:

- **PDF RAG chatbot:** A Streamlit interface using LangChain, OpenAI embeddings, and FAISS.
- **AI group chat:** A FastAPI and MySQL messaging application with an LLM assistant and an Android web wrapper.

The group chat does not currently connect to the PDF chatbot's retrieval pipeline.

## Features

- Upload and process multiple PDFs.
- Split extracted text into overlapping chunks.
- Build a FAISS vector index using OpenAI embeddings.
- Retrieve the four most similar chunks for each question.
- Generate answers using retrieved context.
- Maintain conversation history within the Streamlit session.

## How It Works

1. **Extract:** Read text from uploaded PDFs using PyPDF2.
2. **Chunk:** Split text with a target chunk size of 500 characters and an overlap of 100 characters.
3. **Embed:** Generate vectors using OpenAI embeddings.
4. **Index:** Store vectors in a FAISS index.
5. **Retrieve:** Select the top four similar chunks for a question.
6. **Generate:** Use LangChain's conversational retrieval chain and ChatOpenAI to produce an answer.

Conversation memory supports follow-up questions. The index and conversation are held in application memory; the current implementation does not save them to persistent storage.

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| PDF chatbot interface | Streamlit |
| PDF text extraction | PyPDF2 |
| RAG orchestration | LangChain |
| Vector search | FAISS |
| Embeddings and generation | OpenAI |
| Configuration | python-dotenv |
| Separate group chat | FastAPI, WebSockets, SQLAlchemy, MySQL |
| Group chat frontend | HTML, CSS, JavaScript |
| Android wrapper | Trusted Web Activity |

## Prerequisites

For the PDF chatbot:

- Python 3 with `pip` and `venv`.
- An OpenAI API key with access to embedding and chat models.
- Internet access for API requests.
- PDFs containing extractable text.

The application uses legacy LangChain APIs. A tested dependency lockfile is not included, so compatible package versions may need to be selected before running it.

## Installation

Replace `<repository-url>` with the repository's clone URL:

```bash
git clone <repository-url> rag-chatbot-faiss
cd rag-chatbot-faiss
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies listed by the PDF chatbot:

```bash
python -m pip install \
  streamlit \
  PyPDF2 \
  langchain \
  python-dotenv \
  faiss-cpu \
  openai \
  sentence-transformers \
  llama-cpp-python
```

These packages are not version-pinned. Recent LangChain releases may require migration of the imports and chain APIs used in `embedding/app.py`.

The source imports local-model integrations even though the active pipeline uses OpenAI. These imports can introduce additional dependency requirements.

## Configuration

Create a `.env` file in `embedding/`:

```bash
cd embedding
```

Add your API key:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Keep `.env` out of version control.

The active implementation uses `OpenAIEmbeddings()` and `ChatOpenAI()` without explicit model names. To select models, update their constructors in `embedding/app.py` using options supported by your installed LangChain version.

PDF text is sent to OpenAI for embedding, and retrieved context is used in model requests.

## Usage

From the `embedding/` directory, start the application:

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), then:

1. Upload one or more PDFs in the sidebar.
2. Select **Process** to extract text and build the index.
3. Wait for processing to finish.
4. Enter a question about the documents.
5. Ask follow-up questions in the same session.

Example questions:

> What are the main recommendations in these documents?

> Which section explains the proposed approach?

> Summarize the limitations discussed in the PDFs.

Process documents before asking questions. Uploading another set and selecting **Process** creates a new retrieval chain.

## Local Model Alternatives

The source includes commented alternatives for:

- Hugging Face sentence-transformer embeddings.
- A Hugging Face text-generation pipeline.
- A local Llama model through `LlamaCpp`.

These are configuration examples rather than an active model-switching feature. Enabling them requires code changes, compatible dependencies, and the appropriate model files.

## Additional Application: AI Group Chat

The `groupchat_app_src/` directory contains a separate messaging prototype featuring:

- Registration and login with password hashing and JWT authentication.
- Persistent messages stored in MySQL.
- WebSocket message broadcasting.
- A configurable OpenAI-compatible model endpoint.
- Bot responses triggered by messages containing a question mark.
- An Android Trusted Web Activity wrapper.

See the [group chat README](groupchat_app_src/README.md) for setup instructions.

## Project Structure

| Path | Purpose |
| --- | --- |
| `embedding/app.py` | PDF processing, vector indexing, retrieval, and Streamlit UI |
| `embedding/htmlTemplates.py` | Chat display templates and styling |
| `embedding/readme.md` | Original PDF chatbot setup notes |
| `groupchat_app_src/backend/` | Group chat API, authentication, database, and model client |
| `groupchat_app_src/frontend/` | Browser messaging interface |
| `groupchat_app_src/sql/schema.sql` | Group chat database schema |
| `groupchat_app_src/twa_android_src/` | Android web application wrapper |

## Limitations

- Scanned PDFs require an OCR step that is not implemented.
- PDF extraction quality affects retrieval and answer quality.
- The interface does not explicitly display retrieved passages or page citations.
- Generated answers may contain errors and should be checked against the documents.
- Document processing runs in the Streamlit application; distributed ingestion and indexing are not implemented.
- The repository does not include benchmarks demonstrating sub-second responses or support for 500+ concurrent requests.

## License

No license file is included. Add a `LICENSE` file and update the license badge once a license has been selected.
