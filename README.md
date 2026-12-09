
# RAGOps - Insurance Policy Question Answering System

## Project Overview

RAGOps is a Retrieval-Augmented Generation (RAG) system designed to answer questions about insurance policy documents.

The system retrieves relevant information from insurance policy documents and uses a Large Language Model (LLM) to generate context-aware answers.

## Objectives

- Build an end-to-end RAG pipeline.
- Process and extract information from insurance policy documents.
- Generate embeddings for document retrieval.
- Store and retrieve document vectors using Qdrant.
- Integrate Google Gemini API for answer generation.
- Evaluate retrieval and answer quality.
- Implement a scalable and maintainable RAGOps architecture.

## Technology Stack

- Python
- Google Gemini API
- Qdrant Vector Database
- Sentence Transformers
- LangChain (if required)
- Docker
- Streamlit (planned interface)

## Project Structure

Project structure and implementation details will be updated as development progresses.

## Configuration

1. Clone the repository.
2. Create a Python virtual environment.
3. Install project dependencies.
4. Copy `.env.example` to `.env`.
5. Add your Gemini API key to `.env`.
6. Configure the Qdrant connection.

**Important:** Never commit `.env` or actual API credentials.

## Dataset

The project will use the instructor-approved UBL insurance policy document dataset.

## Development Status

Currently in the initial project setup phase.
