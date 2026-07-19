# Research Paper Search, Summarization, and Analysis with LangChain Agents

## Overview
This notebook demonstrates a comprehensive system for searching, summarizing, extracting keywords from, comparing, and analyzing trends in research papers. It leverages embedding models for semantic search, BART for summarization, KeyBERT for keyword extraction, and integrates these functionalities into a LangChain agent powered by Groq's `llama-3.1-8b-instant` model.

## Features
- **Semantic Search**: Find relevant research papers using FAISS and Sentence Transformers.
- **Paper Summarization**: Generate concise summaries of paper abstracts using a BART-large-CNN model.
- **Keyword Extraction**: Identify key phrases and terms from paper abstracts using KeyBERT.
- **Paper Comparison**: Compare two research papers based on their objectives, methodologies, and contributions.
- **Trend Analysis**: Analyze the occurrence trends of specified keywords over different years (using dummy year data).
- **Paper Recommendation**: Recommend papers similar to a given text input.
- **LangChain Agent**: Orchestrates the above tools using a large language model to respond to natural language queries.

## Setup and Installation
To run this notebook, you need to install the following Python libraries:

```bash
pip install datasets pandas scikit-learn sentence-transformers faiss-cpu keybert transformers langchain langchain-community langchain-core langchain-huggingface langchain-groq httpx
```

**API Key**: You will need a Groq API key. Store it securely in Colab's secrets manager (🔑 icon on the left panel) under the name `groq_key1`.

## Workflow

### 1. Load Data
The notebook starts by loading the `ML-ArXiv-Papers` dataset from Hugging Face datasets, which contains paper titles and abstracts.

### 2. Preprocess Text
Abstracts and titles are combined into a `paper_text` column, and newlines are removed for cleaner processing.

### 3. Generate Embeddings
`SentenceTransformer` (`all-MiniLM-L6-v2`) is used to generate vector embeddings for each paper's `paper_text`. These embeddings capture the semantic meaning of the papers.

### 4. Build FAISS Index
A FAISS (Facebook AI Similarity Search) index is built from the generated embeddings. This allows for efficient similarity search (finding the most similar papers to a given query).

### 5. Implement Search Functionality
Functions are defined to query the FAISS index, retrieve top-k similar papers, and display their titles, abstracts, and calculated similarity scores.

### 6. Summarize Search Results
A `HuggingFacePipeline` with `facebook/bart-large-cnn` is used to create a summarization tool that generates concise summaries of paper abstracts.

### 7. Extract Keywords
`KeyBERT` is initialized with the same Sentence Transformer model to extract the most relevant keywords from a given text.

### 8. Integrate LangChain
- **LLM Setup**: A `ChatGroq` instance (`llama-3.1-8b-instant`) is configured with the API key.
- **Tool Definitions**: Custom tools (`search_and_summarize`, `extract_keywords`, `compare_papers`, `trend_analysis`, `recommend_papers`) are defined using `@tool` decorator, encapsulating the functionalities developed earlier.
- **Agent Creation**: A LangChain agent is created using `create_agent`, which intelligently decides which tool to use based on the user's natural language query.

### 9. Testing the Tools
Various examples demonstrate how to interact with the LangChain agent to:
- Extract keywords from a topic.
- Recommend papers similar to a given text.
- Analyze trends of keywords over a specified period.
- Compare two research papers.

## Key Components
- **`datasets`**: For loading the research paper dataset.
- **`pandas`**: For data manipulation.
- **`sentence_transformers`**: To generate dense vector embeddings of text.
- **`faiss-cpu`**: For efficient similarity search over large datasets of embeddings.
- **`transformers` (`facebook/bart-large-cnn`)**: For abstract summarization.
- **`keybert`**: For extracting keywords from text.
- **`langchain`**: The framework for building LLM-powered applications, including agents and tools.
- **`langchain-groq`**: Integration for using Groq's language models.

## Data Source
- **Dataset**: `CShorten/ML-ArXiv-Papers` from Hugging Face Datasets.

## Troubleshooting API Calls
If API calls appear to be stuck or result in 'Too Many Requests' errors, consider the following:
- **Rate Limits**: Groq (or any LLM provider) imposes rate limits. If you exceed them, requests will be throttled. Wait for a period and try again.
- **API Key**: Ensure your `groq_key1` is correctly set in Colab secrets and is valid.
- **Internal Retries**: LangChain or the underlying Groq client might have internal retry mechanisms that can make execution seem long, even if they eventually succeed or fail after multiple attempts. The implemented error handling helps provide clearer feedback in such scenarios.
- **Restart Runtime**: Sometimes, restarting the Colab runtime can resolve transient network or dependency issues.
