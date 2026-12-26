from langchain_ollama import ChatOllama
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.messages import trim_messages


llm=ChatOllama(
  model="qwen2.5:1.5b",
  temperature=0
)


message=[
  SystemMessage(content="You are a assistent")
]


while True:
  query=input("You: ").strip()

  if query.lower() in ["exit", "quit"]:
    print("Exiting...")
    break

  if not query:
    continue
  message.append(HumanMessage(content=query))
  trimmed_messages = trim_messages(
    message,
    max_tokens=200,
    token_counter="approximate",
    strategy="last",
    include_system=True,
    start_on="human",
    allow_partial=False
  )
  
  response=llm.invoke(trimmed_messages)
  message.append(response)
  print("LLM:", response.content)


  print("Total messages stored:", len(message))
  print("Messages sent to LLM:", len(trimmed_messages))
  print("Token usage:", response.usage_metadata)



