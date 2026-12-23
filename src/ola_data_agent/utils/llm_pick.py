from operator import le

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

MODELS = {
    "high": "gemini-3.1-pro-preview",
    "medium": "gemini-3.5-flash",
    "low": "gemini-3.5-flash-lite",
}
def pick_llm(Level: str):
    """
    Pick the appropriate LLM based on the level of detail required.

    Args:
        Level (str): The level of detail required. Can be 'high', 'medium', or 'low'.

    Returns:
        ChatGoogleGenerativeAI: An instance of the selected LLM.
    """
    level = Level.lower()
    if level not in MODELS:
        raise ValueError(f"Invalid level '{Level}'. Choose from 'high', 'medium', or 'low'.")

    return ChatGoogleGenerativeAI(
        model=MODELS[level],
        temperature=0
    )

# llm_obj = pick_llm("low")
# response = llm_obj.invoke("What is the capital of new Zealand?")
# print(response.content)