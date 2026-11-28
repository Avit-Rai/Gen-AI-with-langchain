from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 200,
        "temperature": 0.7,
        "do_sample": True,
        "return_full_text": False,
    },
)

# Wraps the pipeline so the model's chat template is applied
chat_model = ChatHuggingFace(llm=llm)

chat_history = [
    SystemMessage(content="You are a helpful assistant that summarizes research papers.")
]

while True:
    user_input = input("Enter your query here (or type 'exit' to quit): ").strip()
    chat_history.append(HumanMessage(content=user_input))

    if user_input.lower() == "exit":
        break
    if not user_input:  # ignore empty input
        continue

    response = chat_model.invoke(chat_history)
    chat_history.append(AIMessage(content=response.content))
    print("AI:", response.content)
print(chat_history)