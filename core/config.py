from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# General-purpose LLM (suggestions, analysis)
llm = ChatGroq(
    temperature=0.1,
    model_name="llama3-8b-8192",
    model_kwargs={"response_format": {"type": "json_object"}},
)

# High-accuracy LLM used specifically for routing decisions
router_llm = ChatGroq(
    temperature=0.0,
    model_name="llama3-70b-8192",
    model_kwargs={"response_format": {"type": "json_object"}},
)
