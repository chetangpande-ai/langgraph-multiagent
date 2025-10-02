# multi_agent_groq.py
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_swarm, create_handoff_tool
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# Load environment variables (GROQ_API_KEY should be in .env)
load_dotenv()

# -------------------------
# 1) Define tool functions
# -------------------------
import random
from datetime import datetime, timedelta

def book_flight(from_airport: str, to_airport: str, date: str = None, airline: str = "IndiGo") -> str:
    """Book a flight from one airport to another with optional date and airline."""
    if not date:
        date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    booking_id = f"FL-{random.randint(1000,9999)}"
    return (
        f"✈️ Flight Booking Confirmed!\n"
        f"   • From: {from_airport}\n"
        f"   • To: {to_airport}\n"
        f"   • Date: {date}\n"
        f"   • Airline: {airline}\n"
        f"   • Booking ID: {booking_id}"
    )

def book_hotel(hotel_name: str, checkin: str = None, nights: int = 1, guests: int = 2) -> str:
    """Book a hotel with name, check-in date, nights, and number of guests."""
    if not checkin:
        checkin = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    checkout = (datetime.strptime(checkin, "%Y-%m-%d") + timedelta(days=nights)).strftime("%Y-%m-%d")
    booking_id = f"HT-{random.randint(1000,9999)}"
    return (
        f"🏨 Hotel Booking Confirmed!\n"
        f"   • Hotel: {hotel_name}\n"
        f"   • Check-in: {checkin}\n"
        f"   • Check-out: {checkout}\n"
        f"   • Guests: {guests}\n"
        f"   • Booking ID: {booking_id}"
    )


# Wrap functions as StructuredTool (ensures description is set)
book_flight_tool = StructuredTool.from_function(
    func=book_flight,
    description="Book a flight by specifying source and destination airports."
)

book_hotel_tool = StructuredTool.from_function(
    func=book_hotel,
    description="Book a hotel by providing the hotel name."
)

# -------------------------
# 2) Handoff helpers
# -------------------------
transfer_to_hotel_assistant = create_handoff_tool(
    agent_name="hotel_assistant",
    description="Transfer user to the hotel booking assistant."
)

transfer_to_flight_assistant = create_handoff_tool(
    agent_name="flight_assistant",
    description="Transfer user to the flight booking assistant."
)

# -------------------------
# 3) Define Groq model
# -------------------------
groq_model = ChatGroq(model="openai/gpt-oss-120b")

# -------------------------
# 4) Define Agents
# -------------------------
flight_assistant = create_react_agent(
    model=groq_model,
    tools=[book_flight_tool, transfer_to_hotel_assistant],
    prompt="You are a helpful flight booking assistant. Use tools when appropriate.",
    name="flight_assistant",
)

hotel_assistant = create_react_agent(
    model=groq_model,
    tools=[book_hotel_tool, transfer_to_flight_assistant],
    prompt="You are a helpful hotel booking assistant. Use tools when appropriate.",
    name="hotel_assistant",
)

# -------------------------
# 5) Compose into Swarm
# -------------------------
swarm = create_swarm(
    agents=[flight_assistant, hotel_assistant],
    default_active_agent="flight_assistant",
).compile()

# -------------------------
# 6) Run a test
# -------------------------
# if __name__ == "__main__":
#     user_prompt = "Book a flight from Pune to Delhi and also reserve a room at the Taj Hotel."
#     for chunk in swarm.stream({"messages": [{"role": "user", "content": user_prompt}]}):
#         print(chunk)

if __name__ == "__main__":
    user_prompt = "Book a flight from Pune to Delhi and also reserve a room at the Taj Hotel."

    print("\n--- Conversation Start ---\n")

    for chunk in swarm.stream({"messages": [{"role": "user", "content": user_prompt}]}):
        for agent, state in chunk.items():
            messages = state.get("messages", [])
            for m in messages:
                if isinstance(m, HumanMessage):
                    print(f"👤 User: {m.content}")
                elif isinstance(m, AIMessage):
                    if m.content.strip():
                        print(f"🤖 {agent}: {m.content}")
                elif isinstance(m, ToolMessage):
                    print(f"🛠️ Tool [{m.name}]: {m.content}")

    print("\n--- Conversation End ---")