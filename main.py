from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient

load_dotenv()
tavily = TavilyClient()

@tool 
def search(query: str) -> str:
    """Searches for information about something on web."""
    
    response = tavily.search(query=query)
    return f"Search results for {query}: {response}"

llm = ChatOllama(model="qwen3.5:4b", temperature=0)
tools = [search]
agent = create_agent(model=llm, tools=tools)

def main():
   result = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]})
   print(result)

if __name__ == "__main__":
    main()
