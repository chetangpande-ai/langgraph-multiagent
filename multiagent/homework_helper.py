from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_swarm, create_handoff_tool
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# 1) Define tools
# -------------------------
def solve_addition(a: int, b: int) -> str:
    """Solve an addition problem and return the answer."""
    return f"The answer is {a + b}."

def summarize_text(text: str) -> str:
    """Summarize the given text in one sentence."""
    return f"Summary: {text[:50]}..."  # simple placeholder

# Wrap as StructuredTool
solve_addition_tool = StructuredTool.from_function(
    func=solve_addition,
    description="Solve an addition problem given two numbers."
)

summarize_text_tool = StructuredTool.from_function(
    func=summarize_text,
    description="Summarize a short text."
)

# -------------------------
# 2) Handoff helpers
# -------------------------
transfer_to_english_agent = create_handoff_tool(
    agent_name="english_agent",
    description="Transfer to English helper."
)

transfer_to_math_agent = create_handoff_tool(
    agent_name="math_agent",
    description="Transfer to Math helper."
)

# -------------------------
# 3) Groq model
# -------------------------
groq_model = ChatGroq(model="openai/gpt-oss-120b")

# -------------------------
# 4) Agents
# -------------------------
math_agent = create_react_agent(
    model=groq_model,
    tools=[solve_addition_tool, transfer_to_english_agent],
    prompt="You are a helpful math assistant. Solve addition problems.",
    name="math_agent",
)

english_agent = create_react_agent(
    model=groq_model,
    tools=[summarize_text_tool, transfer_to_math_agent],
    prompt="You are a helpful English assistant. Summarize text or correct grammar.",
    name="english_agent",
)

# -------------------------
# 5) Swarm
# -------------------------
swarm = create_swarm(
    agents=[math_agent, english_agent],
    default_active_agent="math_agent",
).compile()

# -------------------------
# 6) Run
# -------------------------
if __name__ == "__main__":
    user_prompt = "summarize this: 'langchain, langgraph'. Please add 945 + 37"

    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

    print("\n--- Homework Helper Conversation ---\n")

    for chunk in swarm.stream({"messages": [{"role": "user", "content": user_prompt}]}):
        for agent_name, state in chunk.items():
            for m in state.get("messages", []):
                if isinstance(m, HumanMessage):
                    print(f"👤 User: {m.content}")
                elif isinstance(m, AIMessage) and m.content.strip():
                    print(f"🤖 {agent_name}: {m.content}")
                elif isinstance(m, ToolMessage):
                    print(f"🛠️ Tool [{m.name}]: {m.content}")

    print("\n--- End of Conversation ---")
