from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFacePipeline
)

model = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 200,
        "temperature": 0.7,
        "do_sample": True
    }
)

chat_model = ChatHuggingFace(llm=model)

messages = [
    SystemMessage(content="You are a helpful assistant that summarizes research papers."),
    HumanMessage(content="Summarize the research paper 'Attention Is All You Need' in a beginner-friendly style, with a short explanation."),
]   


result = chat_model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)