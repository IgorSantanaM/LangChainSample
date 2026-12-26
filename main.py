from typing import List

from httpx2 import query
from httpx2 import query
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

#from tavily import TavilyClient

load_dotenv()
#tavily = TavilyClient()

#@tool 
#def search(query: str) -> str:
#    """Searches for information about something on web."""
#   
#    response = tavily.search(query=query)
#    return f"Search results for {query}: {response}"

# inheritence
class Source(BaseModel):
    """ Schema for a source used by agent"""
    
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """ Schema for the response from the agent"""
    
    answer:str = Field(description="The answer from the agent")
    sources:List[Source] = Field(default_factory=list, description="List of the sources used by the agent")
    

llm = ChatOllama(model="qwen3.5:4b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools,response_format=AgentResponse)

def main():
   result = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]})
   print(result)

if __name__ == "__main__":
    main()
