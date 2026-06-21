# Production RAG Assistant

A Retrieval-Augmented Generation (RAG) system built from scratch using hybrid retrieval and local LLM inference.

## Features

* PDF document ingestion using PyMuPDF4LLM
* Semantic search using BGE embeddings and FAISS
* Keyword search using BM25
* Hybrid retrieval architecture
* Cross-encoder reranking
* Local LLM inference using Ollama (Llama 3.2)
* Source-aware citations

## Architecture

PDFs → Chunking → Embeddings → FAISS + BM25 → Hybrid Retrieval → Cross-Encoder Reranking → LLM → Answer + Citations

## Tech Stack

* Python
* PyMuPDF4LLM
* Sentence Transformers
* FAISS
* Rank-BM25
* Ollama
* Llama 3.2

## Example Questions

* What is BERT?
* What is self-attention?
* What is masked language modeling?

## Future Enhancements

* Streamlit UI
* RAGAS Evaluation
* LangChain Integration
* LangGraph Multi-Agent Workflow
