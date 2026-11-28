from langchain_core.prompts import ChatPromptTemplate
#from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

chat_template = ChatPromptTemplate([
    ('system', "You are expert in {domain}"),
    ('human',"Please explain '{topic}'"),
])

prompt = chat_template.invoke({'domain': 'AI', 'topic': 'artificial intelligence'})

print(prompt)
