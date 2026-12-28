from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MODEL = "qwen3:1.7b"
MAX_INTERATIONS = 10

@tool
def get_product_price(product_name: str) -> float:
    """Get the price of a product by its ID."""
    prices = {
        "laptop": 19.99,
        "mouse": 29.99,
        "keyboard": 39.99
    }
    return prices.get(product_name, 0)


@tool 
def apply_discount(price: float, discount_tier: str) -> float:
    """
        Apply a discount to a price based on the discount tier.
        Available discount tiers are: bronze, silver, gold.
    """
    
    discounts = {
        "bronze": 5,
        "silver": 12,
        "gold": 23
    }
    discount = discounts.get(discount_tier, 0)
    return round(price * (1 - (discount / 100)), 2)

# --- Agent Loop ---
@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Question: {question}")
    print("=" * 60)
    
    messages = [
        SystemMessage(content=
                      ("You are a helpful assistant that can answer questions about product prices and apply discounts."
                               "STRICT RULES - You must use the tools provided to answer questions about product prices and discounts."
                               "Never Assume or make up prices or discounts. If you don't know the answer, say 'I don't know'."
                               "Only call apply_discount after you have called get_product_price and received a valid price."
                               "Never calculcate the price or discount yourself. Always use the tools provided.")
                      ),
        HumanMessage(content=question),
    ]
    
    for iteration in range(1, MAX_INTERATIONS + 1):
        print(f"Iteration {iteration}:")
        ai_message = llm_with_tools.invoke(messages)
        
        tool_calls = ai_message.tool_calls
        
        if not tool_calls:
            print("Final answer:")
            print(ai_message.content)
            return ai_message.content
        
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
        
        print(f"[Tool Selected] {tool_name} with args: {tool_args}")
        
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found.")
        
        observation = tool_to_use.invoke(tool_args)
        
        print(f"[Observation] {observation}")
        
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation),  tool_call_id=tool_call_id))
    print("Max iterations reached without a final answer.")
        

if __name__ == "__main__":
    print("Helllo langchain agent (.bind_tools)!")
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    