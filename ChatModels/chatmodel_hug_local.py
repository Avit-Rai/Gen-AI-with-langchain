from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

#os.environ["HF_HOME"] = "D:/AI/AI-Models/huggingface"  # Set the Hugging Face cache directory

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 200},
)

chat_model = ChatHuggingFace(llm=llm)
result = chat_model.invoke("Explain artificial intelligence.")
print(result.content)