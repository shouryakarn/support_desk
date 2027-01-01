"""SupportDesk AI - LangChain + Gemini: the chat model, the prompt templates and LLM error handling.

LangChain's role in this project:
- ChatGoogleGenerativeAI     ONE chat model object for every LLM call (same model, same API key)
- ChatPromptTemplate         system prompt + customer message(s), as reusable templates
- with_structured_output()   Gemini must answer with a Pydantic schema (CustomerQuery, RoutingDecision)
- bind_tools()               each specialist sees ONLY its own tool definitions (specialists.py 6)

The same chat model serves the supervisor (supervisor.py) and the three specialist agents
(agent.py specialist_node). The workflow itself is a LangGraph graph (agent.py).
The prompt TEXTS live in prompts.py.
"""

from google.genai import errors as genai_errors
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError, GoogleTimeoutError
from pydantic import BaseModel

from prompts import CLASSIFICATION_PROMPT, CONSOLIDATION_PROMPT, SUPERVISOR_PROMPT, SYSTEM_PROMPT
from schemas import CustomerQuery

# 1. Model settings (the model name and the API key come from .env, see app/config.py)
REQUEST_TIMEOUT_SECONDS = 60  # give up on a Gemini request after 60 seconds instead of hanging
MAX_RETRIES = 2               # LangChain retries a failed request once (1 = no retry)
PLACEHOLDER_KEY = "your_gemini_api_key_here"


def is_api_key_configured(api_key):
    """1a. True if a real-looking Gemini API key is set (not empty, not the .env.example placeholder)."""
    return bool(api_key) and api_key != PLACEHOLDER_KEY


def create_chat_model(api_key, model):
    """2. The LangChain chat model for Gemini. ONE object is shared by the supervisor and all agents."""
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


# 3. Prompt templates. Prompts that contain { } (the JSON examples) are added as a SystemMessage
#    object, so LangChain does not read the braces as template variables.
# 3a. Classification only (CLI classifier mode, main.py)
CLASSIFICATION_TEMPLATE = ChatPromptTemplate.from_messages(
    [SystemMessage(content=CLASSIFICATION_PROMPT), ("human", "{query}")]
)
# 3b. A plain customer reply without tools (CLI --respond mode, main.py)
RESPONSE_TEMPLATE = ChatPromptTemplate.from_messages(
    [SystemMessage(content=SYSTEM_PROMPT), ("human", "{query}")]
)
# 3c. The agent prompt: system instructions + the WHOLE conversation. Used by every specialist
#     (agent.py 8) and by the supervisor's direct reply (supervisor.py 6).
AGENT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", "{instructions}"), MessagesPlaceholder("messages")]
)
# 3d. The supervisor's routing prompt (structured output: schemas.RoutingDecision, supervisor.py 2)
SUPERVISOR_TEMPLATE = ChatPromptTemplate.from_messages(
    [SystemMessage(content=SUPERVISOR_PROMPT), ("human", "{query}")]
)
# 3e. The supervisor's consolidation prompt: several specialist answers -> one reply (supervisor.py 8)
CONSOLIDATION_TEMPLATE = ChatPromptTemplate.from_messages(
    [SystemMessage(content=CONSOLIDATION_PROMPT),
     ("human", "Customer message: {query}\n\nSpecialist answers:\n{answers}")]
)


def classify_query(llm, query):
    """4. LLM CALL (CLI classifier mode): classify a query with structured output.

    with_structured_output(CustomerQuery) sends the Pydantic schema to Gemini and parses the
    answer back into a CustomerQuery. Raises ValueError (incl. Pydantic's ValidationError and
    LangChain's OutputParserException) if the answer is empty or invalid.
    """
    chain = CLASSIFICATION_TEMPLATE | llm.with_structured_output(CustomerQuery)
    result = chain.invoke({"query": query})
    if result is None:
        raise ValueError("Gemini returned an empty classification response.")
    return validate_classification(result)


def validate_classification(data, schema=CustomerQuery):
    """4a. VALIDATION: check LLM output against a Pydantic schema (CustomerQuery or RoutingDecision).

    Accepts raw JSON text, a dict or a model object. Returns the validated object, or raises
    pydantic.ValidationError if a field is missing, malformed or not allowed.
    """
    if isinstance(data, str):
        return schema.model_validate_json(data)
    if isinstance(data, BaseModel):
        data = data.model_dump()
    return schema.model_validate(data)


def classification_input(message, last_reply=None):
    """4b. The text the supervisor classifies: the latest message, plus the previous assistant
    reply as context (so a bare "102" after "Please give me your order ID" is order tracking)."""
    if not last_reply:
        return message
    return f'Previous assistant message: "{last_reply}"\nCustomer\'s latest message: "{message}"'


def get_support_response(llm, customer_query):
    """5. LLM CALL (CLI --respond mode): a plain customer-facing reply (template | model | text parser)."""
    chain = RESPONSE_TEMPLATE | llm | StrOutputParser()
    return chain.invoke({"query": customer_query}) or "Sorry, I could not generate a response. Please try again."


def error_status(error):
    """6. The HTTP status code behind an LLM error (429, 503, ...), or None if there is none.

    LangChain wraps the google-genai errors in its own classes, so we look at the error
    and at the errors it was raised from.
    """
    while error is not None:
        if isinstance(error, GoogleRateLimitError):
            return 429
        if isinstance(error, GoogleTimeoutError):
            return 504
        if isinstance(error, genai_errors.APIError):
            return error.code
        error = error.__cause__
    return None


def llm_error_message(error):
    """6a. Turn an LLM error into a short, readable message for the customer."""
    code = error_status(error)
    if code == 429:
        return "The Gemini rate limit or quota has been reached. Please wait a moment and try again."
    if code == 503:
        return "The Gemini service is temporarily unavailable. Please try again shortly."
    if code == 504:
        return "The Gemini request timed out. Please try again shortly."
    if code is not None and code >= 500:
        return f"Gemini server error ({code}). Please try again later."
    if code is not None:
        return f"Gemini API request error ({code}). Please check the API key and model name in .env."
    return "Sorry, the AI service could not be reached. Please check your internet connection and try again."


def error_info(error):
    """6b. An LLM failure as stored in the graph state: a readable message plus its HTTP status."""
    print(f"  [agent] LLM call failed: {error!r}")  # details go to the server log only
    return {"message": llm_error_message(error), "status": error_status(error)}
