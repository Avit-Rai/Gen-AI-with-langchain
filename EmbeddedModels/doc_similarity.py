from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

document = ["What is the capital of France?",
            "The capital of France is Paris.",
            "France is a country in Europe.",
            "Paris is known for its art, fashion, and culture."]

query = "tell me about fashion"

document_embeddings = embeddings.embed_documents(document)
query_embedding = embeddings.embed_query(query)

similarities = cosine_similarity([query_embedding], document_embeddings)
most_similar_index = np.argmax(similarities)

print(f"Most similar document: {document[most_similar_index]}")

scores = similarities[0]
print("Similarity scores:")
for i, score in enumerate(scores):
    print(f"  Document {i}: {score}")
    
index, score = sorted(enumerate(scores), key=lambda x: x[1])[-1]

print(f"Document {index} has the highest similarity score: {score}")
print(f"Most similar document: {document[index]}")