import inspect

from dotenv import load_dotenv
import re

import ollama

load_dotenv()

from langsmith import traceable

MODEL = "qwen3:1.7b"
MAX_INTERATIONS = 10

@traceable(run_type="tool", name="Get Product Price")
def get_product_price(product_name: str) -> float:
    """Get the price of a product by its ID."""
    prices = {
        "laptop": 19.99,
        "mouse": 29.99,
        "keyboard": 39.99
    }
    return prices.get(product_name, 0)
@traceable(run_type="tool", name="Apply discount")
def apply_discount(price: str, discount_tier: str) -> float:
    """
        Apply a discount to a price based on the discount tier.
        Available discount tiers are: bronze, silver, gold.
    """
    price = float(price)
    discounts = {
        "bronze": 5,
        "silver": 12,
        "gold": 23
    }
    discount = discounts.get(discount_tier, 0)
    return round(price * (1 - (discount / 100)), 2)

tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

def get_tool_description(tools_dict):
    descriptions = []
    for tool_name, tool_func in tools_dict.items():
        original_function = getattr(tool_func, "__wrapped__", tool_func)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(original_function) or "No description available."
        descriptions.append(f"{tool_name}{signature}: {docstring}")
    return "\n ".join(descriptions)

tool_descriptions = get_tool_description(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""

Use the following tools to answer the question. You must use the tools provided to answer questions about product prices and discounts. Never assume or make up prices or discounts. If you don't know the answer, say 'I don't know'. Only call apply_discount after you have called get_product_price and received a valid price. Never calculate the price or discount yourself. Always use the tools provided.
{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
… (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought: 
"""
@traceable(name="Ollma chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    return ollama.chat(model=model, messages=messages, options=options)

@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)
    
    prompt = react_prompt.format(question=question)
    scratchpad = ""
    
    for iteration in range(1, MAX_INTERATIONS + 1):
        print(f"Iteration {iteration}:")
        full_prompt = prompt + scratchpad

        
        response = ollama_chat_traced(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation"], "temperature": 0}
        )
        output = response.message.content
        print(f"[AI Response] {output}")
        
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer
        
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)
        
        if not action_match or not action_input_match:
            print("No valid Action or Action Input found in the AI response.")
            break
        
        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()
        
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]
        
        print(f"[Tool executing] {tool_name} with args: {args}")
        if tool_name not in tools:
            observation = f"Tool '{tool_name}' not found. Available tools: {list[str](tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))
            
        print(f"[Tool Result] {observation}")
        
        scratchpad += f"{output}\nObservation: {observation}\nThought:"
    
    print("ERROR - Maximum iterations reached without finding a final answer.")
    return None

if __name__ == "__main__":
    print("Helllo langchain agent (.bind_tools)!")
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    