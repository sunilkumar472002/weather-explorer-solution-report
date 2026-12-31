# AI Document Assistant (RAG Demo)

A deployable Streamlit demonstration that lets a user upload PDF documents, index their text, ask questions, and receive answers grounded in retrieved passages.

> Portfolio/demo project. It is not evidence of prior production work. Add your own API key in Streamlit secrets before running.

## Features
- PDF upload and text extraction with pypdf
- Chunking with overlap
- Semantic retrieval using OpenAI embeddings and cosine similarity
- Answers grounded in retrieved passages using an OpenAI chat model
- Displays retrieved source filenames and page numbers
- Simple Streamlit interface

## Run locally
1. Use Python 3.10+.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set an API key:
   ```bash
   export OPENAI_API_KEY="your-key"
   ```
   On Windows PowerShell:
   ```powershell
   $env:OPENAI_API_KEY="your-key"
   ```
4. Start:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. Create a new app in Streamlit Community Cloud and select `ai-document-assistant/app.py`.
3. Add `OPENAI_API_KEY` in the app's Secrets settings:
   ```toml
   OPENAI_API_KEY = "your-key"
   ```
4. Deploy. Never commit your API key.

## Technical flow
PDF upload -> text extraction -> overlapping chunks -> embeddings -> cosine-similarity retrieval -> LLM answer with source references.

## Limitations
- Requires an OpenAI API key and incurs API usage costs.
- PDF text extraction may not work well for scanned/image-only PDFs; OCR is not included.
- Retrieval quality depends on document quality and chunk settings.
- Do not upload confidential or sensitive documents.
