****🧠 TeleNetAI: A Proactive Agentic AI System using RAG (Llama 3)********
****📘 Project Overview****

TeleNetAI is a Proactive Agentic AI system designed to provide intelligent, context-aware responses for customer support in a telecom environment.
The system combines Retrieval-Augmented Generation (RAG) with the Llama 3 Large Language Model to generate accurate, reliable, and domain-specific answers.

It acts as an intelligent chatbot agent that can understand user queries, fetch relevant data from a knowledge base, and respond with precision — bridging the gap between automation and human-like reasoning.

****🎯 Objective****

To build an Agentic AI solution capable of proactive and intelligent decision-making for customer support use cases, improving response accuracy and reducing manual intervention.

****🧩 Key Features****

🗂️ RAG-based knowledge retrieval — Enhances LLM accuracy using local data context.

🤖 Agentic architecture — The model acts as an autonomous agent, performing reasoning beyond simple prompts.

💬 Interactive chatbot UI — Built with Streamlit for real-time query handling.

🔍 Context-aware responses — Integrates semantic search using FAISS vector embeddings.

⚙️ Local model execution — Runs via Ollama using the Llama 3 model for privacy and control.

****🧠 Why Agentic AI?****

Traditional AI workflows are static and rule-based, whereas Agentic AI is dynamic, self-reasoning, and can decide actions autonomously.
This allows TeleNetAI to analyze context, recall relevant documents, and generate domain-accurate answers — ideal for customer service use cases.

****🏗️ System Architecture****

User Input (via Streamlit Chat UI)

Query Embedding (FAISS) — Converts query into vector space for similarity search.

Document Retrieval (RAG) — Fetches top relevant chunks from the local dataset.

Context + Query fed into Llama 3 — Generates response grounded in retrieved facts.

Response displayed on UI

****⚙️ Tech Stack****
Component	Technology
Programming Language	Python
Interface Framework	Streamlit
Agentic Framework	LangChain
Model Provider	Ollama
LLM Used	Llama 3
Vector Database	FAISS
Data Source	TeleNet customer support knowledge base
Environment	Conda (telenetai)
****📄 Installation & Setup****
Prerequisites

Install Anaconda

Install Ollama

Install Llama 3 model

ollama pull llama3

Create Environment
conda create -n telenetai python=3.11
conda activate telenetai

Install Dependencies
pip install streamlit langchain faiss-cpu ollama

Run the Application
streamlit run app.py

****🧩 Project Components****

app.py — Main chatbot interface and logic

rag_utils.py — Handles document embedding, vector storage, and retrieval

data/ — Contains the knowledge base used for RAG

vectorstore/ — Saved FAISS vector database

****👩‍💻 Roles & Contribution****
Member	Contribution
Radhika Dabholkar	UI Design, Streamlit Integration, Prompt Engineering
MIchelle De Melo	Backend Logic, RAG Implementation, Ollama Integration
****🚧 Challenges Faced****

GPU memory errors while initializing Llama 3 locally.

Integration issues between Ollama API and LangChain.

Port conflicts (11434) during model serving.

Handling response consistency in multi-turn conversations.

**🧮 Example Prompt Flow**
User: How can I check my data balance on TeleNet?
Agent: (Retrieves relevant info from database)
Agent: You can check your data balance by dialing *123# or using the TeleNet mobile app.

**🔗 References**

Ollama Documentation

LangChain Framework

FAISS by Facebook AI

Meta Llama 3 Model Card


Streamlit Documentation
