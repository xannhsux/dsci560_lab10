# PDF Retrieval Interface

The default `app.py` is now a Streamlit client for the asynchronous retrieval service. See the [root README](../README.md) for setup, configuration, API examples, and measured performance.

## Start the Interface

From the repository root, with the retrieval API running:

```bash
python -m pip install -r embedding/requirements.txt
streamlit run embedding/app.py
```

Set `RAG_API_URL` to override `http://localhost:8010`, and set `RAG_API_KEY` if backend authentication is enabled.

## Original LangChain Prototype

`legacy_app.py` preserves the original standalone PDF chatbot. It uses PyPDF2, legacy LangChain imports, OpenAI embeddings, a FAISS Top-4 retriever, and conversation memory. It is separate from the new worker pipeline and is not included in the current performance measurements.

The legacy app needs compatible historical dependencies and an `OPENAI_API_KEY`. Its commented local-model alternatives require code changes and model files; they are not active runtime options.
