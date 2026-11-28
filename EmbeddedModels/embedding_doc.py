from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)# this give vector

document = ["What is the capital of France?",
            "The capital of France is Paris.",
            "France is a country in Europe.",
            "Paris is known for its art, fashion, and culture."]

result = embeddings.embed_documents(document)
print(str(result))