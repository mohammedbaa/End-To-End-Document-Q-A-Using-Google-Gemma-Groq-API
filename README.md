About

This project is an end-to-end Document Question Answering (QA) application built using Groq-hosted LLMs, FAISS vector search, and Streamlit.

The application loads PDF documents from a local directory, converts them into semantic embeddings using Hugging Face sentence-transformer models, and stores them in a FAISS vector database for efficient retrieval. When a user submits a query, the system performs similarity search over the document embeddings and generates accurate, context-grounded responses using the LLaMA 3.3 70B model served via Groq.

Key features include:

Local PDF document ingestion

Semantic vector search using FAISS

Free and open-source Hugging Face embeddings

High-performance inference using Groq-hosted LLaMA models

Context-aware, retrieval-augmented generation (RAG)

Interactive Streamlit interface with similarity search visualization

Secure API key handling via environment variables

This project demonstrates a production-style Retrieval-Augmented Generation (RAG) pipeline, suitable for enterprise document search, compliance analysis, research assistants, and AI engineering portfolios.
