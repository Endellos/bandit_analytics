import numpy as np
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
import os


# Load environment variables from .env file
load_dotenv()

# Access the environment variables
api_key = os.getenv('API_KEY')

# print(f"API Key: {api_key}")

# Initialize the language model
generator = pipeline('text-generation', model='gpt2')

# Load a pre-trained sentence transformer model
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Sample documents to index (this would be your knowledge base)
documents = [
    "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation.",
    "Flask is a micro web framework for Python.",
    "FastAPI is a modern web framework for building APIs with Python."
]

# Encode documents into embeddings
document_embeddings = embedder.encode(documents)

# Create an FAISS index
dimension = document_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(document_embeddings)

def retrieve(query, top_k=1):
    """Retrieve top-k documents relevant to the query."""
    query_embedding = embedder.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    return [documents[i] for i in indices[0]]

def generate_response(query):
    """Generate response using retrieved documents."""
    retrieved_docs = retrieve(query)
    augmented_input = query + " ".join(retrieved_docs)
    print()
    response = generator(augmented_input, max_length=50, num_return_sequences=1)
    return response[0]['generated_text']

# Example usage
query = "Tell me about Python programming language."
response = generate_response(query)
print("Generated Response:")
print()
print(response)
