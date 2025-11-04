# utils.py

from sentence_transformers import SentenceTransformer
import faiss
import os
import numpy as np

def load_embedding_model():
    """
    Load the sentence transformer model for embeddings.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


def load_knowledge_base(data_dir="knowledge_base"):
    """
    Load all text (.txt) files from the knowledge base folder.

    Args:
        data_dir (str): Path to the folder containing text documents.

    Returns:
        list: A list of text documents.
    """
    documents = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".txt"):
                with open(os.path.join(root, file), "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:  # Avoid empty files
                        documents.append(content)
    return documents


def build_faiss_index(documents, model):
    """
    Build a FAISS index for document embeddings.

    Args:
        documents (list): A list of text documents.
        model (SentenceTransformer): Preloaded embedding model.

    Returns:
        tuple: (index, embeddings)
    """
    if not documents:
        raise ValueError("No documents found in the knowledge base.")

    # Encode all documents into embeddings
    embeddings = model.encode(documents, convert_to_numpy=True)
    dimension = embeddings.shape[1]

    # Build FAISS index
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, embeddings


def retrieve_similar_docs(query, docs, index, model, top_k=3):
    """
    Retrieve the top_k most similar documents for a given query using FAISS index.

    Args:
        query (str or list): The user query as a string (or list of strings).
        docs (list): The list of documents in the knowledge base.
        index (faiss.IndexFlatL2): The FAISS index containing document embeddings.
        model (SentenceTransformer): The embedding model.
        top_k (int): Number of similar documents to retrieve.

    Returns:
        list[str]: The top_k most relevant documents as strings.
    """
    # Ensure query is a string
    if isinstance(query, list):
        query = " ".join(query)

    # Encode query
    query_vector = model.encode([query])

    # Search FAISS index
    distances, indices = index.search(np.array(query_vector, dtype=np.float32), top_k)

    # Retrieve only text documents (not dicts)
    similar_docs = []
    for i in indices[0]:
        if i < len(docs):
            doc = docs[i]
            # If doc is a dict, get its 'text' field; else use as-is
            if isinstance(doc, dict) and "text" in doc:
                similar_docs.append(doc["text"])
            elif isinstance(doc, str):
                similar_docs.append(doc)

    return similar_docs
