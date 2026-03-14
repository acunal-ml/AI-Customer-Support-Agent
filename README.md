# 🌐 AI-Powered Multi-Agent Customer Support Center

This project is an enterprise-grade Smart Customer Support and Sales platform built using **CrewAI**, **LangChain**, and **Local LLMs (Ollama / Llama 3.1)** to run entirely offline and free of charge. 

Unlike traditional chatbots, it utilizes a "Router-Worker" architecture. The system accurately parses customer intent and delegates complex tasks to highly specialized, autonomous AI agent crews.

## ✨ Key Features

* 🔒 **100% Local & Free:** All LLM inference runs locally via Ollama. It ensures absolute data privacy (no data leaks) with zero external API costs.
* 🇹🇷 **Flawless Multilingual Processing:** While the backend agents reason and execute tool-calling in English for maximum logical accuracy, a dedicated Editor Agent translates and formats the final output into perfect, professional Turkish.
* 🧠 **Psychological & Sociological Analysis:** The Technical Support Agent solves issues using RAG, while the Communication Agent analyzes the customer's sentiment (e.g., panic, frustration) and adapts its tone to provide empathetic, human-like responses.
* 📚 **Advanced RAG Pipeline:** Company policies and technical documents are vectorized in ChromaDB and served to the customer with zero hallucination via a Retrieval-Augmented Generation (RAG) architecture.
* 🌍 **Live Data Fetching:** Product Information and Comparison crews autonomously scrape the Wikipedia API to retrieve, structure, and analyze live hardware specifications.

## 🏗️ System Architecture

Following the *Separation of Concerns* principle, the system is divided into 3 distinct Crews:
1.  **Tech Support Crew:** Scans internal PDF/TXT data via RAG, performs sentiment analysis on the prompt, and delivers step-by-step troubleshooting without hallucinating.
2.  **Product Info Crew:** Scans Wikipedia and internal catalogs to extract structured technical hardware specs (Processor, Display, Camera, etc.).
3.  **Comparison Crew:** Executes multi-tool calling to evaluate multiple devices simultaneously and generates unbiased, data-driven "Pros & Cons" analyses.

## 🚀 Installation and Usage

To run this project locally on your machine, follow these steps:

**1. Prerequisites**
* Ensure you have [Ollama](https://ollama.com/) installed on your system.
* Pull the required models via your terminal:
    ```bash
    ollama run llama3.1
    ollama pull nomic-embed-text
    ```

**2. Clone the Repository**
```bash
cd AI-Customer-Support-Agents
pip install -r requirements.txt


**3. Build the RAG Vector Database**
* Place your internal company documents (.txt or .pdf) inside the data/knowledge_base/ directory, then generate the embeddings:
    ```bash
    python src/rag/vector_store.py
    ```

**4. Start the Application**
* The system consists of a backend API and a frontend UI. Run them in two separate terminal windows:
    ```bash
    # Terminal 1: Start the FastAPI Backend
    python api.py

    # Terminal 2: Start the Streamlit UI
    streamlit run app.py
    ```