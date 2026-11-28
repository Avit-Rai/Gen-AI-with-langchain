from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv # load environment variables from .env file
load_dotenv()

chat_model = ChatAnthropic(model_name="claude-3-opus")
result = chat_model.invoke("Write a poem about the beauty of nature.") # prompt to the LLM
print(result)

print(result.content) # print the content of the response   

