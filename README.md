# SupportDesk AI

**A multi-agent customer support backend built with Gemini, LangChain, LangGraph, FastAPI, MySQL and RAG.**

A signed-in customer chats with one endpoint (`POST /chat`). Behind it, a **supervisor** agent decides which **specialist agents** (Knowledge, Operations, Sales) should work on the message. The specialists use **tools** (real Python functions) to read and change data in MySQL or search company documents in ChromaDB. Risky actions (cancelling an order) wait for the customer's explicit **yes**. Conversations are remembered across requests and server restarts.

> **How to read this document.** Section F (execution pipeline) and Section G (dry runs) are the heart of it. Every step names the **file**, the **function** and the **comment number** in the code (for example `agent.py 8a` = the comment or docstring starting with `8a.` in `agent.py`). Comment numbers are unique within each file.

---

## Table of contents

- [A. Project overview](#a-project-overview)
- [B. Technology stack and responsibilities](#b-technology-stack-and-responsibilities)
- [C. Overall system architecture (HLD)](#c-overall-system-architecture-hld)
- [D. Complete folder structure](#d-complete-folder-structure)
- [E. Agent architecture](#e-agent-architecture)
- [F. Complete code execution pipeline](#f-complete-code-execution-pipeline)
- [G. Practical execution examples and dry runs](#g-practical-execution-examples-and-dry-runs)
- [H. Prompt engineering and LLM calls](#h-prompt-engineering-and-llm-calls)
- [I. RAG pipeline](#i-rag-pipeline)
- [J. Database and memory architecture](#j-database-and-memory-architecture)
- [K. API endpoints and security](#k-api-endpoints-and-security)
- [L. Setup, execution and testing (Windows)](#l-setup-execution-and-testing-windows)
- [M. Limitations and future scope](#m-limitations-and-future-scope)
- [N. Quick revision and interview summary](#n-quick-revision-and-interview-summary)

---

## A. Project overview

### What SupportDesk AI is

SupportDesk AI is the backend of an AI customer support assistant for a fictional online shop, "SupportDesk Store". It exposes a REST API (FastAPI). Customers register, log in (JWT), and chat with the assistant. The assistant can:

- answer policy questions (returns, refunds, shipping, warranty, FAQs) **from the company's own documents**,
- look up the customer's **own** orders, refunds and payment details in MySQL,
- cancel an order (**only after the customer says yes**) and initiate a **simulated** refund,
- open support tickets (escalation to a human team),
- record **simulated** sales leads for bulk purchase inquiries and report their status.

### The real-world problem it solves

Support teams answer the same kinds of questions all day: *where is my order*, *what is your return policy*, *cancel my order*, *where is my refund*. A plain FAQ bot cannot act on real data, and a plain chatbot (an LLM alone) invents order statuses and policies. SupportDesk AI combines an LLM's language understanding with **verified data** (database + documents) and **backend-enforced rules** (ownership, approvals, permissions).

### Why Agentic AI is relevant

An *agent* is an LLM that does not just answer: it **decides what to do next** (which agent, which tool, which arguments), **acts** through tools, **observes** the results, and repeats until it can answer (the **ReAct** loop: reason → act → observe). Customer support needs exactly this: one message may need a database lookup, a document search and an action, in an order the system cannot know in advance.

### Difference from a traditional chatbot

| Traditional chatbot | SupportDesk AI |
|---|---|
| Answers from the model's training data; may invent facts | Answers only from **tool results** (MySQL, ChromaDB) |
| One prompt, one answer | A **supervisor** routes to **specialist agents**, each with its own prompt and tools |
| Cannot act | Calls **tools** that read and write real data |
| No safety around actions | **Human approval** before cancelling; ownership and permissions checked **in Python** |
| Forgets between requests | **Persistent memory** (LangGraph checkpoints in SQLite) |

### Implemented functionalities

1. **Gemini LLM via LangChain** — one chat model object for every LLM call (`llm.py`).
2. **Structured outputs** — Gemini must answer with Pydantic schemas (`CustomerQuery`, `RoutingDecision`).
3. **Prompt engineering** — role prompts, rules, few-shot examples, grounding rules (`prompts.py`).
4. **Tool calling** — 8 business tools + 1 handoff tool, with Pydantic argument schemas (`tools.py`, `specialists.py`).
5. **RAG** — 5 Markdown documents → 42 chunks → local embeddings (all-MiniLM-L6-v2, ONNX) → ChromaDB → semantic search with a similarity threshold (`rag.py`).
6. **REST API** — FastAPI with Swagger UI; auth, chat, orders, tickets, refunds, sales endpoints (`app/`).
7. **Authentication** — Argon2 password hashing, JWT access tokens (`app/security.py`).
8. **MySQL + SQLAlchemy + Alembic** — 6 tables, 4 migrations (`app/models.py`, `alembic/`).
9. **LangGraph multi-agent workflow** — supervisor, dispatch, three specialists, shared tools node, approval nodes, error node (`agent.py`).
10. **Multi-agent routing, collaboration and handoffs** with safety limits (`supervisor.py`).
11. **Persistent conversation memory and checkpointing** — SQLite checkpointer, one thread per chat session (`memory.py`, `app/sessions.py`).
12. **Human-in-the-Loop approval** — `interrupt()` pauses the graph until the customer answers yes/no (`approval.py`, `agent.py 12`).
13. **Order management, simulated refunds, support tickets, sales leads** (`tools.py`).
14. **Security** — ownership checks, per-agent tool permissions (twice), approval binding, duplicate prevention, session isolation.
15. **205 automated tests** — no API key, no MySQL and no internet needed (fake LLM, temporary SQLite).

### Concept map by learning day

| Day | Concept | Where it lives now |
|---|---|---|
| 1 | Gemini, prompts, structured output, classification + routing | `llm.py`, `prompts.py`, `schemas.py`, `main.py` (classifier mode) |
| 2 | Agent with tools, ReAct loop, human approval | `tools.py`, `approval.py`, `agent.py` |
| 3 | RAG (chunking, embeddings, ChromaDB) | `rag.py`, `knowledge_base/` |
| 4 | FastAPI, JWT, MySQL, SQLAlchemy, Alembic | `app/`, `alembic/`, `seed.py` |
| 5 | LangChain + LangGraph, checkpointed memory | `llm.py`, `agent.py`, `memory.py` |
| 6 | Supervisor + specialist agents, handoffs, sales leads | `supervisor.py`, `specialists.py`, `agent.py` |

### Scope and limitations (short version)

In scope: one shop, two demo customers, simulated payments, refunds and sales leads, English documents, a single server process. **No real money is moved, no email is sent and no salesperson is notified.** No frontend (Swagger UI is the test client). Details in [Section M](#m-limitations-and-future-scope).

---

## B. Technology stack and responsibilities

| Technology | Why it is used | Exact responsibility in this project |
|---|---|---|
| **Python 3** | Main language | All backend code |
| **Gemini** (`gemini-3.5-flash-lite`, set by `GEMINI_MODEL`) | The LLM ("the brain") | Classification, agent selection (routing), tool selection, argument generation, answer writing, combining answers |
| **LangChain** (`langchain-core`, `langchain-google-genai`) | Standard way to talk to an LLM | Chat model object (`ChatGoogleGenerativeAI`), prompt templates, message objects, `with_structured_output()`, `bind_tools()`, tool definitions |
| **LangGraph** | Orchestrating agent workflows as graphs | Nodes, edges, conditional routing, the ReAct loop, shared state, `interrupt()` for approvals, checkpointing |
| **Pydantic** | Data validation | LLM output schemas, tool argument schemas, API request/response models |
| **FastAPI** + **Uvicorn** | Web framework + server | HTTP endpoints, request validation, dependency injection (auth, DB session), Swagger UI |
| **MySQL 8** | Relational database | Business data: users, orders, refunds, tickets, chat sessions, sales leads |
| **SQLAlchemy 2** + **PyMySQL** | ORM + MySQL driver | Python classes ↔ tables, queries, transactions, row locks |
| **Alembic** | Database migrations | Creates and upgrades the tables (4 versioned migrations) |
| **PyJWT** | JSON Web Tokens | Signed, expiring access tokens (HS256) |
| **argon2-cffi** | Password hashing | Argon2id hashes; plain passwords are never stored |
| **all-MiniLM-L6-v2 (ONNX)** | Local embedding model (free, no API key) | Turns document chunks and search queries into 384-number vectors |
| **ChromaDB** | Vector database | Stores chunk vectors on disk (`chroma_db/`), cosine similarity search |
| **SQLite** (`langgraph-checkpoint-sqlite`) | Small file database | Stores LangGraph checkpoints = conversation memory + paused approvals (`checkpoints.db`) |
| **python-dotenv** | Configuration | Loads secrets and settings from `.env` |
| **unittest** + `httpx` (TestClient) | Testing | 205 tests with a fake LLM and a temporary database |

### Who does what (the most important distinction)

| Layer | Responsibility | Where |
|---|---|---|
| **LLM (Gemini)** | *Decides and writes*: classifies the message, chooses agents, chooses tools, writes tool arguments, writes the final text | Called only in `supervisor.route_request`, `agent.specialist_node`, `supervisor.direct_reply`, `supervisor.consolidate` (+ CLI-only `llm.classify_query`, `llm.get_support_response`) |
| **LangChain** | *Talks to the LLM*: builds prompts, sends messages, parses structured output, attaches tool definitions | `llm.py`, `specialists.py 6`, `tools.py 14` |
| **LangGraph** | *Runs the workflow*: which node runs next, the loop, shared state, pause/resume, saving state | `agent.py 15` (graph), `memory.py` |
| **Python backend** | *Executes and enforces*: runs tools, validates arguments, checks ownership, permissions, approvals, limits, duplicates | `tools.py`, `approval.py`, `supervisor.py` (rules), `agent.py tools_node` |
| **FastAPI** | *HTTP*: endpoints, authentication, request/response models, error codes | `app/main.py`, `app/routers/`, `app/dependencies.py`, `app/security.py` |
| **MySQL** | *Structured business data* | `app/models.py` |
| **Embedding model** | *Text → vector* (documents at indexing time, queries at search time) | inside ChromaDB, configured in `rag.py 6` |
| **ChromaDB** | *Vector storage + similarity search* | `rag.py` |
| **SQLite checkpointer** | *Conversation state + graph checkpoints* | `memory.py` |

**Rule of thumb:** the LLM *proposes*; Python *decides whether it is allowed* and *does it*.

---

## C. Overall system architecture (HLD)

```
                    ┌───────────────────────────────────────────────────────────────┐
  Customer          │                     FastAPI  (app/main.py)                    │
  (Swagger UI,      │                                                               │
   any HTTP client) │  /auth/*  ──► app/security.py  (Argon2 hash, JWT create/check)│
        │           │  /orders /tickets /refunds /sales ──► tools.py functions ─────┼──┐
        │  HTTPS/   │  /chat ─┐                                                     │  │
        └─ JSON ───►│         ▼                                                     │  │
                    │  get_tool_context: JWT ─► user_id + DB session = ToolContext  │  │
                    │  app/sessions.py: session_id ─► thread_id (MySQL)             │  │
                    │         │                                                     │  │
                    │         ▼  agent.run_turn(graph, thread_id, message, ctx)     │  │
                    └─────────┼─────────────────────────────────────────────────────┘  │
                              ▼                                                        │
   ┌──────────────────────── LangGraph workflow (agent.py) ──────────────────────────┐ │
   │                                                                                 │ │
   │  supervisor ──► dispatch ──► knowledge_agent ─┐   ┌──► ask_approval ──►         │ │
   │   (routing      (next task)  operations_agent ├──►tools        human_approval   │ │
   │    LLM call)        ▲        sales_agent ◄────┘   (shared,     (interrupt:      │ │
   │                     │           │  (LLM call      backend      wait for yes/no) │ │
   │                     └───────────┘   per step)     execution)                    │ │
   │                     └──► final_response ──► END   (LLM call only if needed)     │ │
   │                                                                                 │ │
   │  state (SupportState) saved after EVERY node ──────► SQLite checkpointer        │ │
   └──────┬───────────────────────────────┬──────────────────────┬────────────────────┘ │
          │ prompts + tool definitions    │ tool calls           │ save / load state    │
          ▼                               ▼                      ▼                      │
   ┌──────────────┐        ┌───────────────────────────┐   ┌────────────────┐          │
   │ Gemini API   │        │ tools.py (Python backend) │◄──┘ checkpoints.db │          │
   │ (via         │        │ validation, ownership,    │◄─────────────────────────────┘
   │  LangChain)  │        │ permissions, transactions │
   └──────────────┘        └──────┬──────────────┬─────┘
                                  ▼              ▼
                           ┌───────────┐   ┌────────────────────────────┐
                           │  MySQL    │   │ ChromaDB (chroma_db/) +     │
                           │ business  │   │ local embedding model       │
                           │ data      │   │ (company documents)         │
                           └───────────┘   └────────────────────────────┘
```

### The architecture in simple words

1. **FastAPI** receives the HTTP request. For protected endpoints it reads the JWT, loads the user, and opens a database session. Together these form a **`ToolContext`** — the trusted "who is asking" object.
2. **`POST /chat`** finds (or creates) the customer's chat session in MySQL. Each session points to a **LangGraph thread ID**.
3. **`agent.run_turn`** runs the **LangGraph graph** on that thread. The **checkpointer** first loads the thread's saved state (earlier messages, current order, any paused approval).
4. The **supervisor** node asks Gemini (one structured call) *what kind of message is this and which specialists are needed?*
5. **Dispatch** hands tasks to specialists **one at a time**.
6. Each **specialist** sends its prompt + the conversation to Gemini, with **only its own tools** attached. Gemini either answers or asks for tool calls.
7. The shared **tools** node runs the requested tools in Python — after checking that the active agent is allowed to use them — against **MySQL** or **ChromaDB**, and puts the results back into the conversation. The specialist reads them and continues (the ReAct loop).
8. A cancellation never runs directly: it creates a **pending approval**; the graph **pauses** (`interrupt`) and asks the customer *yes or no*. The next message **resumes** the graph.
9. **Final response** produces one reply (combining several specialists' answers if needed). The state is checkpointed and the API returns JSON.

The regular REST endpoints (`/orders`, `/tickets`, `/refunds`, `/sales`) call the **same tool functions** directly, without any LLM, so security rules are identical in chat and REST.

---

## D. Complete folder structure

```
support_desk/
├── main.py                 CORE   Command-line entry point (classifier mode, interactive agent mode)
├── agent.py                CORE   LangGraph workflow: nodes, conditional edges, build_graph, run_turn
├── supervisor.py           CORE   Supervisor: routing LLM call, task plan, handoff rules, limits, final reply
├── specialists.py          CORE   The 3 specialist agents (prompt + allowed tools), tool binding, permission check
├── approval.py             CORE   Human-in-the-Loop: pending approval, yes/no question, approved cancellation
├── tools.py                CORE   The 8 business tools, ownership checks, argument schemas, registry, execute_tool
├── rag.py                  CORE   RAG: load, chunk, embed, index (ChromaDB), search
├── llm.py                  CORE   LangChain chat model for Gemini, prompt templates, LLM error handling
├── prompts.py              CORE   Every prompt text sent to Gemini
├── schemas.py              CORE   LLM output schemas (Pydantic) and the shared graph state (SupportState)
├── memory.py               CORE   SQLite checkpointer (conversation memory) helpers
├── app/                    CORE   The FastAPI backend
│   ├── main.py                    FastAPI app: startup (lifespan), routers, DB error handlers, /health
│   ├── config.py                  Settings from .env (DB URL, JWT, Gemini, checkpoint path)
│   ├── database.py                SQLAlchemy engine, SessionLocal, Base, get_db (one session per request)
│   ├── models.py                  ORM models: User, Order, Ticket, Refund, ChatSession, SalesLead
│   ├── schemas.py                 API request/response models (Pydantic)
│   ├── security.py                Argon2 hashing, JWT create/decode, get_current_user
│   ├── dependencies.py            get_tool_context, get_agent_graph, tool-error → HTTP status mapping
│   ├── sessions.py                Chat sessions (owner + thread ID), per-session locks
│   └── routers/                   One file per API area
│       ├── auth.py                /auth/register, /auth/login, /auth/me
│       ├── chat.py                /chat and /chat/sessions
│       ├── orders.py              /orders (list, track, cancel, refund)
│       ├── tickets.py             /tickets
│       ├── refunds.py             /refunds
│       └── sales.py               /sales/leads (read-only)
├── knowledge_base/         DATA   5 company documents (Markdown): faq, refund, return, shipping, warranty
├── sample_data.py          DATA   Demo users, orders and refunds (description only)
├── seed.py                 DATA   Idempotent script that writes the demo data to MySQL (--reset restores it)
├── alembic/                MIGRATIONS
│   ├── env.py                     Reads DATABASE_URL from .env (never from alembic.ini)
│   └── versions/                  0001 users/orders/tickets, 0002 payments + refunds,
│                                  0003 chat_sessions, 0004 sales_leads
├── alembic.ini             CONFIG Alembic settings (no credentials)
├── requirements.txt        CONFIG Pinned Python dependencies
├── .env.example            CONFIG Template of the settings (copy to .env)
├── .env                    CONFIG Your secrets (git-ignored, never share)
├── .gitignore              CONFIG
├── tests/                  TESTS  205 automated tests (fake LLM, temporary SQLite DB and checkpoints)
│   ├── __init__.py                Points every setting at an isolated test environment
│   ├── helpers.py                 DatabaseTestCase, FakeLLM (scripted LLM), helper functions
│   └── test_*.py                  11 test files (see Section L)
├── chroma_db/              GENERATED  Vector database files (rebuilt with: python rag.py --rebuild)
├── checkpoints.db          GENERATED  LangGraph conversation memory (may contain customer messages)
├── pdf/                    DOCS   Learning material (day-by-day revision PDFs); not used by the code
├── venv/                   GENERATED  Python virtual environment
└── README.md               DOCS   This document
```

**Categories:** **CORE** = application logic · **DATA** = demo data and documents · **MIGRATIONS** = database schema history · **CONFIG** = settings · **TESTS** = automated tests · **GENERATED** = created at runtime, safe to rebuild (do not edit by hand) · **DOCS** = documentation.

**Dependency direction (who imports whom):** `app/routers` → `agent` → `supervisor`, `specialists`, `approval` → `tools` → `rag`, `app/models`. `llm`, `prompts`, `schemas` are shared by the agent files. Nothing imports `main.py` except the tests.

---

## E. Agent architecture

### One LLM, four roles

There is exactly **one** chat model object (`llm.create_chat_model`, `llm.py 2`). The four "agents" differ only in **what they are told** (prompt) and **what they can use** (tools):

| Agent | Prompt | Tools (bound to its model) | LLM calls |
|---|---|---|---|
| **Supervisor** | `SUPERVISOR_PROMPT` (routing), `SUPERVISOR_REPLY_PROMPT`, `CONSOLIDATION_PROMPT` | **none** (structured output instead) | 1 routing call per message; +1 only for small talk or combining several answers |
| **Knowledge Agent** | `SHARED_AGENT_RULES` + `KNOWLEDGE_AGENT_PROMPT` | `search_knowledge_base`, `handoff_to_agent` | usually 2 (search, then answer) |
| **Operations Agent** | `SHARED_AGENT_RULES` + `OPERATIONS_AGENT_PROMPT` | `get_order_status`, `check_cancellation_eligibility`, `cancel_order`, `get_refund_status`, `create_ticket`, `handoff_to_agent` | 2–4 |
| **Sales Agent** | `SHARED_AGENT_RULES` + `SALES_AGENT_PROMPT` | `create_sales_lead`, `get_lead_status`, `handoff_to_agent` | 1–2 |

How the same model becomes three specialists (`specialists.py 6`):

```python
def bind_specialist_models(llm):
    return {name: llm.bind_tools(tool_definitions(name)) for name in SPECIALISTS}
```

```python
SPECIALISTS = {   # specialists.py 2
    "knowledge":  Specialist(name="knowledge",  title="Knowledge Agent",  prompt=KNOWLEDGE_AGENT_PROMPT,
                             tools=("search_knowledge_base",)),
    "operations": Specialist(name="operations", title="Operations Agent", prompt=OPERATIONS_AGENT_PROMPT,
                             tools=("get_order_status", "check_cancellation_eligibility", "cancel_order",
                                    "get_refund_status", "create_ticket")),
    "sales":      Specialist(name="sales",      title="Sales Agent",      prompt=SALES_AGENT_PROMPT,
                             tools=("create_sales_lead", "get_lead_status")),
}
```

### Supervisor (`supervisor.py`, nodes in `agent.py 6, 7, 10`)

- **Classifies and routes** in ONE structured call (`route_request`, `supervisor.py 2`). Gemini must return a `RoutingDecision`:
  `{"category", "intent", "priority", "tasks": [{"agent", "task"}, ...]}`.
- **Plans** (`plan_tasks`, `3a`, deterministic): at most one task per agent; if the LLM gave no tasks but a specialist category, that specialist gets the whole message; category `other` with no tasks → nobody, the supervisor answers itself.
- **Dispatches** tasks one at a time (`agent.dispatch_node`, `agent.py 7`), enforcing `MAX_AGENT_RUNS = 3`.
- **Decides handoffs** (`request_handoff`, `supervisor.py 5`).
- **Writes the final reply** (`agent.final_response_node`, `agent.py 10`): its own short reply (no specialist), the single specialist's answer unchanged, or a combination of several answers (`consolidate`, `supervisor.py 8`).
- Has **no business tools** — it never touches orders, refunds or leads.

### Knowledge Agent

Answers policy and FAQ questions **only** from passages returned by `search_knowledge_base` (RAG). It must end with `Source: file.md (Section)` lines and must say "I don't have that information" when `found=false`. It hands off order-specific questions to Operations.

### Operations Agent

Handles the customer's own orders: status, payment, cancellation, refunds, tickets. For a cancellation the prompt prescribes: `get_order_status` → `check_cancellation_eligibility` → `cancel_order` (which only *requests* approval). It must never say money was "sent" for refunds that are Initiated/Processing. It hands off policy questions to Knowledge.

### Sales Agent

Collects purchase requirements (product is essential; quantity and other requirements optional), creates a sales lead **only when the customer asks for or agrees to a follow-up**, and reports lead status. No catalogue, prices, stock or checkout. It cannot change a lead's status.

### Tool permissions — enforced twice

1. **LLM side** (`specialists.py 6`): each agent's model is bound to only its tool definitions, so Gemini normally cannot even see other tools.
2. **Backend side** (`specialists.py 7` `is_tool_allowed`, used in `agent.py 9b`): the tools node refuses any tool that is not in the **active** agent's list, even if the LLM sends its name anyway. The active agent is set by `dispatch_node`, never by the LLM.

```python
# agent.py 9b
if name in TOOL_REGISTRY and not is_tool_allowed(agent_name, name):
    result = error_result("not_permitted", f"{title} is not allowed to use {name}. "
                                           f"Use {HANDOFF_TOOL} if another agent is needed.")
```

### Shared state, collaboration and handoffs

- **Shared state** (`schemas.SupportState`, `schemas.py 6`): all agents read and write the same state — the full conversation (`messages`), `current_order_id`, `current_lead_id`, `pending_tasks`, `completed_tasks`, `active_agent`, `tool_results`, `pending_approval`, counters.
- **Sequential collaboration:** agents run one after another. A later agent's prompt includes the earlier agents' answers ("Already answered by other agents…", `agent.py 3`), so it does not repeat them.
- **Handoff:** a specialist calls the control tool `handoff_to_agent(agent, task)`. The tools node (`agent.py 9a`) asks `supervisor.request_handoff`: if allowed, a new task is queued and runs after the current agent finishes.
- **Handoff refused** when: invalid arguments; handoff to itself; target already involved in this turn (prevents ping-pong); `handoff_count ≥ MAX_HANDOFFS (2)`; or planned runs would reach `MAX_AGENT_RUNS (3)`.

### Execution limits (why the system can never loop forever)

| Limit | Value | Where | What happens |
|---|---|---|---|
| `MAX_ITERATIONS` | 5 LLM calls per agent per task | `agent.py 1`, enforced in `8d` | open tool calls are closed with "not executed", the task ends with `LIMIT_REPLY` |
| `MAX_AGENT_RUNS` | 3 specialist runs per message | `supervisor.py 1`, `4` | remaining tasks are reported with `UNFINISHED_NOTE` (`agent.py 10b`) |
| `MAX_HANDOFFS` | 2 per message | `supervisor.py 1`, `5b` | handoff refused; agent answers what it can |
| `RECURSION_LIMIT` | 60 node runs per invoke | `agent.py 1`, `16e` | LangGraph raises `GraphRecursionError` → `LIMIT_REPLY` |
| One cancellation per message | — | `agent.py 9c` | second `cancel_order` in the same step is refused |
| `MAX_SESSIONS_PER_USER` | 20 | `app/sessions.py` | `POST /chat` without session → 429 |

### The LangGraph graph (`agent.py 15`)

```
START → supervisor ─┬─(error)──────────────────────────────► handle_error → END
                    └─► dispatch ─┬─(task)──► <agent>_agent ─┬─(tool calls)─► tools ─┬─► same <agent>_agent (loop)
                         ▲        │                          │                       └─(pending approval)─► ask_approval
                         │        │                          ├─(answer)──► dispatch                          │
                         │        │                          ├─(informal "do you want me to cancel?")─► ask_approval
                         │        │                          └─(LLM error)─► handle_error                    ▼
                         │        └─(no task left)─► final_response ─┬─► END                         human_approval
                         │                                           └─(error)─► handle_error        (interrupt)
                         └────────────── "yes"/"no" ◄──────────────────────────────────────────────────┘
                                         anything else ─► supervisor (new request)
```

Nodes: `supervisor`, `dispatch`, `knowledge_agent`, `operations_agent`, `sales_agent`, `tools`, `final_response`, `ask_approval`, `human_approval`, `handle_error`. Conditional edges are the small functions `route_after_supervisor`, `route_after_dispatch`, `route_after_agent`, `route_after_tools`, `route_after_final` (`agent.py 14a–14e`).

---

## F. Complete code execution pipeline

This follows the real order of execution for `POST /chat`, from server start to the JSON response.

### F1. Application startup

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 1 | `app/config.py` | module level | 1–5 | `load_dotenv()` reads `.env`: `DATABASE_URL`, `JWT_SECRET_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `CHECKPOINT_DB_PATH` | 2 |
| 2 | `app/database.py` | `make_engine`, `SessionLocal` | 2, 3 | Creates the SQLAlchemy engine (connection pool to MySQL; connects lazily) and the session factory | 3 |
| 3 | `tools.py` | module level | 14, 14b, 14c | Builds `TOOL_REGISTRY`, wraps the functions as LangChain `StructuredTool`s, converts them to tool **definitions** (JSON schemas without `ctx`) | 4 |
| 4 | `specialists.py` | module level | 2, 4 | Defines the 3 specialists and the handoff tool definition | 5 |
| 5 | `app/main.py` | `lifespan` | 1a | `require_database_url()`, `require_jwt_secret()` — stop early with a clear message if settings are missing/weak | 6 |
| 6 | `app/main.py` → `rag.py` | `sync_knowledge_base` → `build_index` | 1b → 10, 7 | Indexes new/changed knowledge base chunks into ChromaDB (unchanged chunks are skipped) | 7 |
| 7 | `app/main.py` → `memory.py` | `get_checkpointer` | 1c → 2 | Opens/creates `checkpoints.db` (SQLite) | 8 |
| 8 | `app/main.py` → `llm.py` | `create_chat_model` | 1c → 2 | Creates ONE `ChatGoogleGenerativeAI` (if the API key is configured; otherwise `/chat` returns 503) | 9 |
| 9 | `agent.py` | `build_graph` | 15a–15d | Binds tools per specialist (`specialists.bind_specialist_models`), adds nodes and edges, compiles the graph with the checkpointer. Stored in `app.state.agent_graph` | Server ready |

### F2. Authentication and request handling

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 10 | `app/routers/auth.py` | `login` | 2 | `POST /auth/login` (form: username=email, password) → `authenticate_user` | 11 |
| 11 | `app/security.py` | `authenticate_user`, `verify_password` | 5, 4 | Looks up the email, verifies the Argon2 hash (dummy hash for unknown emails, so timing is equal) | 12 |
| 12 | `app/security.py` | `create_access_token` | 6 | Signs a JWT `{"sub": user_id, "type": "access", "iat", "exp"}` with HS256 → returned as `access_token` | client stores it |
| 13 | `app/routers/chat.py` | `chat` | 1 | `POST /chat` with header `Authorization: Bearer <token>` and body `{"message", "session_id"?}`. FastAPI validates the body (`app/schemas.py ChatRequest`: 1–2000 chars, trimmed) | 14 |
| 14 | `app/dependencies.py` | `get_tool_context` | 3 | Dependencies run first: `get_db` opens a DB session (`app/database.py 4`); `get_current_user` (`app/security.py 8`) decodes the JWT (`7`) and loads the active user → `ToolContext(db, user_id)` | 15 |
| 15 | `app/dependencies.py` | `get_agent_graph` | 4 | Returns the compiled graph (503 if the server has no Gemini key) | 16 |

### F3. Conversation session

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 16a | `app/routers/chat.py` → `app/sessions.py` | `chat` → `get_session` | 1a → 2 | **With** `session_id`: load the row **only if it belongs to this user** (else 404) | 17 |
| 16b | `app/routers/chat.py` → `app/sessions.py` | `chat` → `create_session` | 1a → 1 | **Without** `session_id`: insert a `chat_sessions` row with a random public ID and a new random `thread_id` (`memory.new_thread_id`, `memory.py 3`); 429 at 20 sessions | 17 |
| 17 | `app/routers/chat.py` | `chat` | 1b | Takes the per-session lock (`app/sessions.py 5`); sets `ctx.session_id` (approvals are bound to it) | 18 |

### F4. LangGraph invocation and state initialisation

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 18 | `agent.py` | `run_turn` | 16c, 16d | Builds `{"configurable": {"thread_id"}, "recursion_limit": 60}` (`memory.thread_config`). **Branch:** if the thread is paused at an interrupt → input = `Command(resume=message)` (go to F9); else input = `{"messages": [HumanMessage(message)]}` | 19 |
| 19 | `agent.py` | `run_turn` → `graph.invoke(..., context=ctx)` | 16e | LangGraph **loads the saved state** of this thread from the checkpointer, appends the new message (`add_messages` reducer), and passes `ctx` as **runtime context** (never saved) | 20 |

### F5. Supervisor classification and routing

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 20 | `agent.py` | `supervisor_node` | 6a, 6b | Reads the latest message and the previous assistant reply; resets the per-turn fields (keeps `current_order_id`, `current_lead_id`) | 21 |
| 21 | `llm.py` | `classification_input` | 4b | Builds the text to classify: `Previous assistant message: "..."\nCustomer's latest message: "..."` (or just the message) | 22 |
| 22 | `supervisor.py` | `route_request` | 2 | **LLM CALL #1** — `SUPERVISOR_TEMPLATE | llm.with_structured_output(RoutingDecision)`; validates with `llm.validate_classification` (`llm.py 4a`) | 23 |
| 23 | `supervisor.py` | `plan_tasks` | 3a | Backend turns the decision into `pending_tasks` (one task per agent) | 24 |
| 24 | `agent.py` | `route_after_supervisor` | 14a | `error` → `handle_error`; else → `dispatch`. (Invalid decision = no error: empty plan, supervisor answers itself) | 25 |

### F6. Specialist execution, prompt construction and LLM invocation

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 25 | `agent.py` | `dispatch_node` | 7 | Pops the next task (if `agent_runs < 3`), sets `active_agent`, `active_task`, resets `iteration_count` | 26 |
| 26 | `agent.py` | `route_after_dispatch` | 14b | → `"<agent>_agent"` node, or `final_response` when no task is left (go to F10) | 27 |
| 27 | `agent.py` | `build_instructions` | 3 | System prompt = `SHARED_AGENT_RULES` + agent prompt + task + other agents' answers + classification + current order/lead | 28 |
| 28 | `llm.py` | `AGENT_TEMPLATE` | 3c | `[system: instructions] + [the whole conversation]` | 29 |
| 29 | `agent.py` | `specialist_node` | 8a | **LLM CALL** — `model_with_tools.invoke(prompt)`; the model only has this agent's tool definitions | 30 |

### F7. LLM tool selection → backend validation and execution → database

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 30 | `agent.py` | `specialist_node` | 8c / 8e | **Branch A:** response has `tool_calls` (e.g. `get_order_status({"order_id": "102"})`) → stored in messages → 31. **Branch B:** text answer → `finish_task` (`5`) stores it as the agent's report → back to `dispatch` (step 25). **Branch C:** iteration limit → `8d` | 31 / 25 |
| 31 | `agent.py` | `route_after_agent` | 14c | `active_agent` still set → `tools` | 32 |
| 32 | `agent.py` | `tools_node` | 9a–9e | For each tool call: **9a** handoff → `supervisor.request_handoff`; **9b** permission check; **9c** `cancel_order` → `approval.request_cancellation_approval` (go to F9); **9d** duplicate in this turn → reuse earlier result; **9e** otherwise `execute_tool` | 33 |
| 33 | `tools.py` | `execute_tool` → `validate_tool_call` | 16a → 15, 15a | Unknown tool / missing or unexpected arguments rejected; `ctx` added by the backend (`16b`); Pydantic validates value types | 34 |
| 34 | `tools.py` | e.g. `get_order_status` → `find_order` | 4 → 3c | **MySQL**: `SELECT ... WHERE id = :id AND user_id = :ctx.user_id` (ownership). Or **ChromaDB** via `search_knowledge_base_tool` (`9`) → `rag.search_knowledge_base` (`rag.py 11`) | 35 |
| 35 | `tools.py` | write tools (`create_ticket`, `create_sales_lead`, `cancel_order`) | 7b, 11c, 6d → 3g | Insert/update, then `commit_or_error`: success is reported **only after the commit worked**; on failure roll back and return `database_error` | 36 |

### F8. Returning tool results to the LLM (the loop)

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 36 | `agent.py` | `tools_node` | 9f, 9g | Remembers `current_order_id` / `current_lead_id`, records `tool_results`, appends one `ToolMessage` (JSON result) per call to the conversation | 37 |
| 37 | `agent.py` | `route_after_tools` | 14d | Pending approval → `ask_approval` (F9); else back to the **same** agent node (step 27) — the LLM now reads the tool results and decides again (ReAct loop, max 5 iterations) | 27 / F9 |

### F9. Human approval: interruption and resumption

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 38 | `approval.py` | `request_cancellation_approval` | 3a–3c | Validates arguments, checks ownership + eligibility (`tools.check_cancellation_eligibility`, `tools.py 5`), creates a `PendingApproval` (action, order, user, session, refund amount). **Nothing is cancelled.** | 39 |
| 39 | `agent.py` | `ask_approval_node` | 11 | Adds the backend's fixed question (`approval.approval_question`, `approval.py 4`) to the conversation and sets `reply` | 40 |
| 40 | `agent.py` | `human_approval_node` | 12a | `interrupt({...})` **pauses the graph**; the checkpointer saves it; `graph.invoke` returns; the API answers with `awaiting_approval: true` | customer replies |
| 41 | `agent.py` | `run_turn` | 16d | Next message on the same session: the thread has an interrupt → `Command(resume=message)` | 42 |
| 42 | `agent.py` | `human_approval_node` | 12b | Re-runs from the top; `interrupt()` now **returns** the message. Checks `approval_matches` (`approval.py 5`): same user, same session, Operations Agent, same order | 43 |
| 43 | `agent.py` → `approval.py` | `human_approval_node` → `execute_approved_cancellation` | 12c → 6a–6c | **"yes"** (exact: yes, y, yes please, confirm, approve, go ahead): re-check ownership + eligibility, then `tools.cancel_order` (`tools.py 6`: `SELECT ... FOR UPDATE`, status → Cancelled, simulated refund row, ONE commit). Reply = `approval.cancellation_message` (`7`). **No LLM call.** | 44 |
| 43b | `agent.py` | `human_approval_node` | 12d | **"no"** (no, n, no thanks, don't, do not, keep it, stop): order unchanged | 44 |
| 43c | `agent.py` | `human_approval_node` | 12e | **Anything else:** approval withdrawn; message goes to the `supervisor` as a new request (step 20) | 20 |
| 44 | `agent.py` | `human_approval_node` | 12f | Approval cleared (one use), outcome stored as the Operations Agent's report → `dispatch` (remaining tasks, if any) → `final_response` | 45 |

### F10. Final response, checkpoint and API response

| Step | File | Function/Class | Comment | What happens | Next step |
|---|---|---|---|---|---|
| 45 | `agent.py` → `supervisor.py` | `final_response_node` | 10a | **No reports:** `direct_reply` (**LLM CALL**, `supervisor.py 6`). **One report:** used as is (no LLM call). **Several:** `consolidate` (**LLM CALL**, `supervisor.py 8`; citations re-added in `8a`) | 46 |
| 46 | `agent.py` | `final_response_node` | 10b | Adds `UNFINISHED_NOTE` if tasks were left because of limits; appends the reply as an `AIMessage` | 47 |
| 47 | `agent.py` | `route_after_final` | 14e | → `END` (or `handle_error`) | 48 |
| 48 | LangGraph | checkpointer | — | The final state of the thread is saved in `checkpoints.db` (it was also saved after every node) | 49 |
| 49 | `agent.py` | `run_turn` | 16f | Builds `TurnResult`: `reply`, `tools_used`, `sources` (`16a`), `agents_used` (`16b`), `pending_order_id`, `failed` | 50 |
| 50 | `app/routers/chat.py` | `chat` | 1d | LLM failure → HTTP 429/503 with a readable message; else returns `ChatResponse` JSON | done |

**Error branch:** if any LLM call fails (quota, network, timeout), the node stores `error` (`llm.error_info`, `llm.py 6b`) → `handle_error_node` (`agent.py 13`) removes this turn's messages from memory (`RemoveMessage`) so the saved history stays valid, and the API returns 429 (rate limit) or 503.

### Key code snippets

**One customer turn — start or resume** (`agent.py 16d`):
```python
config = memory.thread_config(thread_id, RECURSION_LIMIT)
if graph.get_state(config).interrupts:
    graph_input = Command(resume=message)          # the graph is waiting for yes/no
else:
    graph_input = {"messages": [HumanMessage(content=message)]}
state = graph.invoke(graph_input, config, context=ctx)   # ctx = trusted ToolContext
```

**Routing LLM call** (`supervisor.py 2`):
```python
chain = SUPERVISOR_TEMPLATE | llm.with_structured_output(RoutingDecision)
result = chain.invoke({"query": query})
return validate_classification(result, RoutingDecision)
```

**Specialist LLM call** (`agent.py 8a`):
```python
prompt = AGENT_TEMPLATE.invoke({"instructions": build_instructions(state, specialist),
                                "messages": state["messages"]})
response = model_with_tools.invoke(prompt)     # answer text OR tool_calls
```

**Ownership check used by every order tool** (`tools.py 3c`):
```python
query = select(Order).where(Order.id == int(clean_id), Order.user_id == ctx.user_id)
order = ctx.db.scalars(query.execution_options(populate_existing=True)).first()
if order is None:   # missing OR someone else's: the same message
    return None, None, error_result("not_found", f"Order #{clean_id} was not found in your account.")
```

**Pausing for approval** (`agent.py 12a`):
```python
answer = interrupt({"type": "cancel_order_approval", "order_id": pending.order_id,
                    "question": approval.approval_question(pending)})
```

---

## G. Practical execution examples and dry runs

**Legend.** ✅ **Verified** = actually produced by this code (smoke test against the real MySQL database on the developer machine, real ChromaDB searches, or the automated tests). 💡 **Illustrative** = what Gemini typically returns; real wording and exact tool choices can vary between runs.

**Common prerequisites:** server running (`uvicorn app.main:app --reload`), demo data seeded, logged in as **Alice** (`alice@example.com`), every request is `POST /chat` with `Authorization: Bearer <token>`. Examples 3→4 must use the **same** `session_id`; examples 6→7→8 must use the same `session_id` (use a fresh session for 6, so no earlier order is "the order most recently discussed").

**LLM call count depends on the path:**

| Path | LLM calls |
|---|---|
| Small talk / unrelated (no specialist) | 2 (routing + direct reply) |
| One specialist, one tool | 3 (routing + tool decision + answer) |
| One specialist, three tools in sequence | 4–5 |
| Two specialists | 6 (routing + 2 + 2 + consolidation) |
| Resume with "yes"/"no" | **0** |

---

### Example 1 — "What is the status of my order 102?"

- **Endpoint:** `POST /chat` `{"message": "What is the status of my order 102?"}` (new session).
- **Order:** `chat` (`app/routers/chat.py 1`) → `create_session` → `run_turn` (`agent.py 16c`) → `supervisor_node` (6) → `dispatch_node` (7) → `operations_agent` = `specialist_node` (8) → `tools_node` (9) → `execute_tool` (`tools.py 16`) → `get_order_status` (`tools.py 4`) → `specialist_node` (8) → `dispatch_node` → `final_response_node` (10).
- **Supervisor (LLM call 1)** receives `SUPERVISOR_PROMPT` + `"What is the status of my order 102?"`. 💡 Returns:
  `{"category": "operations", "intent": "order_tracking", "priority": "medium", "tasks": [{"agent": "operations", "task": "Get the status of order 102"}]}`
- **Selected agent:** Operations Agent.
- **Operations Agent (LLM call 2)** receives system = shared rules + operations prompt + "Your task in this request: Get the status of order 102" + classification; messages = the conversation; tools = the 5 operations tools + handoff. 💡 Returns a tool call: `get_order_status({"order_id": "102"})`.
- **Python:** `tools_node` 9b (allowed) → `execute_tool` → `validate_tool_call` → `get_order_status(ctx, "102")` → `find_order` → **MySQL** `orders WHERE id=102 AND user_id=<Alice>`.
- **Tool result** ✅ (same function, verified through `GET /orders/102`):
  `{"success": true, "order_id": "102", "item": "USB-C Charger", "status": "Pending", "estimated_delivery": "2027-01-03", "amount": "24.99", "currency": "USD", "payment_method": "Mastercard", "payment_status": "Paid"}`
- **Operations Agent (LLM call 3)** reads the `ToolMessage` and 💡 answers: "Your order #102 (USB-C Charger) is Pending and is expected to arrive on January 3, 2027. It was paid with Mastercard ($24.99)."
- **Final response:** one report → used unchanged (no extra LLM call).
- **Persisted:** messages (customer, tool call, tool result, reply), `current_order_id = "102"`. **API response:** `agents_used: ["operations"]`, `tools_used: ["get_order_status"]`, `awaiting_approval: false`.
- **Security note:** as Alice, "order 201" (Bob's) gives ✅ `Order #201 was not found in your account.`

---

### Example 2 — "What is your return policy?"

- **Endpoint:** `POST /chat`.
- **Supervisor (LLM call 1)** 💡: `{"category": "knowledge", "intent": "return_policy", "priority": "low", "tasks": [{"agent": "knowledge", "task": "Explain the return policy"}]}`.
- **Knowledge Agent (LLM call 2)** 💡 tool call: `search_knowledge_base({"query": "What is the return policy?"})`.
- **Python:** `execute_tool` → `search_knowledge_base_tool` (`tools.py 9`) → `rag.search_knowledge_base` (`rag.py 11`): validate query (11a) → `retrieve` (8): ChromaDB embeds the query with all-MiniLM-L6-v2 and returns the top 4 chunks by cosine similarity → keep those with similarity ≥ 0.40 (11c).
- **Database:** **ChromaDB** collection `support_desk_kb`.
- **Tool result** ✅ (real search, `python rag.py --search "What is your return policy?"`):

  | Rank | Similarity | Source |
  |---|---|---|
  | 1 | 0.691 | `return_policy.md (Condition of Returned Items)` |
  | 2 | 0.653 | `return_policy.md (Return Window)` |
  | 3 | 0.648 | `return_policy.md (Damaged, Defective or Wrong Items)` |
  | 4 | 0.619 | `return_policy.md (How to Start a Return)` |

  Result shape: `{"success": true, "query": "...", "found": true, "results": [{"source": "...", "text": "Return Policy - Return Window\nYou can return most items within 30 days...", "similarity": 0.653}, ...]}`
- **Knowledge Agent (LLM call 3)** 💡 writes a grounded answer: "You can return most items within 30 days of delivery (holiday purchases until January 31). Items must be unused, in original packaging… Source: return_policy.md (Return Window), return_policy.md (Condition of Returned Items)".
- **Persisted:** the conversation. **API response:** `sources: [the 4 sources above]`, `agents_used: ["knowledge"]`.

---

### Example 3 — "Please cancel my order 105."

- **Prerequisite:** order 105 must be **Pending** + **Paid** (seed state). ⚠️ On the developer's database it is currently Cancelled from earlier testing — run `python seed.py --reset` first.
- **Supervisor (LLM call 1)** 💡: `{"category": "operations", "intent": "order_cancellation", "priority": "medium", "tasks": [{"agent": "operations", "task": "Cancel order 105"}]}`.
- **Operations Agent** follows its prompt rule (get status → check eligibility → cancel):
  - LLM call 2 💡 → `get_order_status({"order_id": "105"})` → Pending, Paid, $149.99, Apple Pay.
  - LLM call 3 💡 → `check_cancellation_eligibility({"order_id": "105"})` → `tools.py 5`: `{"eligible": true, "refund_on_cancel": true, "refund_amount": "149.99", ...}`.
  - LLM call 4 💡 → `cancel_order({"order_id": "105"})`.
- **Python:** `tools_node` **9c**: `cancel_order` is in `APPROVAL_REQUIRED_TOOLS` → **not executed** → `approval.request_cancellation_approval` (`approval.py 3`) re-checks ownership + eligibility and creates
  `PendingApproval{action: "cancel_order", order_id: "105", user_id: <Alice>, session_id: <this session>, refund_amount: "149.99", requested_by: "operations"}`.
  The LLM receives: `{"success": true, "order_id": "105", "status": "awaiting_customer_approval", "message": "The order has NOT been cancelled. ..."}`.
- `route_after_tools` (14d) → `ask_approval_node` (11) → `human_approval_node` (12a) → **`interrupt()`**: graph paused and checkpointed.
- **Reply** ✅ (fixed backend text, verified in the automated run):
  "Order #105 is eligible for cancellation. If you confirm, a refund of $149.99 to your original payment method will be initiated. Do you want me to cancel it? Please reply yes or no."
- **API response:** `awaiting_approval: true`, `pending_order_id: "105"`, `agents_used: ["operations"]`. **MySQL unchanged** (order still Pending).

---

### Example 4 — "Yes, confirm the cancellation."

- **Prerequisite:** same `session_id` as Example 3, approval pending.
- `run_turn` (16d) sees the interrupt → `Command(resume="Yes, confirm the cancellation.")` → `human_approval_node` re-runs; `interrupt()` returns the message; `approval_matches` passes (12b).
- **Important — actual behaviour** ✅ (verified with the real graph): the reply is compared **exactly** (lower case, trailing "."/"!" removed) with the approval words. `"yes, confirm the cancellation"` is **not** an exact match, so **12e** applies: the approval is **withdrawn** and the message is routed to the supervisor as a **new request**. The Operations Agent (whose context still says "Order most recently discussed: #105") 💡 calls `cancel_order` again → a **new formal approval** → the **same yes/no question is asked again**. The order is **not** cancelled yet.
- The customer then replies **`yes`** → `approval.APPROVE_REPLIES` match → **12c**: `execute_approved_cancellation` (`approval.py 6`): matching approval (6a) → re-check ownership + eligibility (6b) → `tools.cancel_order` (6c → `tools.py 6`): `SELECT ... FOR UPDATE`, `status = "Cancelled"`, insert refund `RFD-XXXXXXXX` (status **Initiated**, $149.99, Apple Pay), order `payment_status = "Refund Pending"`, **one commit**.
- **No LLM call** for the "yes" turn. ✅ Reply (verified, refund ID differs each time):
  "Done. Order #105 has been cancelled. A refund of $149.99 to your Apple Pay has been initiated (refund RFD-4616BEF3). It has not been paid out yet; you can ask me for its status at any time."
- **Persisted:** approval cleared (one use), conversation updated, `tool_results` = `cancel_order`. **MySQL:** order Cancelled + refund row. **API:** `awaiting_approval: false`, `tools_used: ["cancel_order"]`.
- **Why so strict?** A clear "yes" is the only thing that can move money (even simulated). Ambiguous replies ("yes, but…") never trigger the action. Replying just `yes` (or `confirm`, `approve`, `go ahead`) cancels immediately.

---

### Example 5 — "What is the refund status of order 104, and how long do refunds usually take?"

- **Supervisor (LLM call 1)** 💡 — two parts, two agents (this is the few-shot example in the prompt):
  `{"category": "operations", "intent": "refund_status_and_timeline", "priority": "medium", "tasks": [{"agent": "operations", "task": "Get the refund status of order 104"}, {"agent": "knowledge", "task": "Find the refund processing time policy"}]}`
- **Dispatch #1 → Operations Agent:** LLM call 2 💡 `get_refund_status({"order_id": "104"})` → **MySQL** (`tools.py 8`). ✅ Result (verified through `GET /orders/104/refund`):
  `{"refund_id": "RFD-DEMO0104", "order_id": "104", "amount": "39.50", "payment_method": "Visa", "status": "Completed", "status_meaning": "The payment provider has confirmed the refund to the original payment method.", "money_returned": true, ...}`
  LLM call 3 💡: "The refund RFD-DEMO0104 of $39.50 for order #104 is Completed: it was returned to your Visa."
- **Dispatch #2 → Knowledge Agent:** its prompt now includes "Already answered by other agents: Operations Agent: …". LLM call 4 💡 `search_knowledge_base({"query": "How long do refunds take?"})` → **ChromaDB**. ✅ Real top results: `refund_policy.md (Refund Processing Times)` 0.761 and 0.731, `refund_policy.md (Refunds for Cancelled Orders)` 0.662, `refund_policy.md (Checking the Status of a Refund)` 0.647.
  LLM call 5 💡: "Approved refunds are issued within 5–7 business days after inspection; cards take an extra 2–5 business days… Refunds for cancelled orders are issued within 3–5 business days. Source: refund_policy.md (Refund Processing Times), refund_policy.md (Refunds for Cancelled Orders)".
- **Final response:** two reports → `consolidate` (**LLM call 6**, `CONSOLIDATION_PROMPT`); any `Source:` line the LLM drops is re-added by code (`supervisor.py 8a`).
- **API response:** `agents_used: ["operations", "knowledge"]`, `tools_used: ["get_refund_status", "search_knowledge_base"]`, `sources: [...]`.
- **Alternative path:** if the supervisor routes only to Operations, the Operations Agent 💡 calls `handoff_to_agent({"agent": "knowledge", "task": "refund processing time"})`; `supervisor.request_handoff` accepts it and the Knowledge Agent runs next.

---

### Example 6 — "I want to purchase 50 ergonomic office chairs. Please arrange a sales follow-up."

- **Prerequisite:** fresh session.
- **Supervisor (LLM call 1)** 💡: `{"category": "sales", "intent": "bulk_purchase_inquiry", "priority": "medium", "tasks": [{"agent": "sales", "task": "Arrange a sales follow-up for 50 ergonomic office chairs"}]}`.
- **Sales Agent (LLM call 2)** — the customer explicitly asked for a follow-up, so 💡 `create_sales_lead({"product": "ergonomic office chairs", "quantity": 50})`.
- **Python:** `tools.py 11`: validate product/quantity/requirements (11a) → **duplicate check**: an open lead (New/In Progress) for the same product of the same user? (11b) → insert `sales_leads` row with `user_id = ctx.user_id`, `status = "New"`, commit (11c). The LLM can choose neither the owner nor the status.
- **Tool result** 💡 (new lead): `{"success": true, "already_exists": false, "lead_id": "LEAD-1A2B3C4D", "product": "ergonomic office chairs", "quantity": 50, "requirements": null, "status": "New", "created_at": "...", "note": "This is a simulated sales follow-up request. No sales representative has been notified."}`
  **Branch** ✅: on the developer's database Alice already has an open lead `LEAD-2A3DB8AB` for "ergonomic office chairs" (50, "delivery before March"), so an identical product text returns **that** lead with `already_exists: true` instead of creating a duplicate.
- **Sales Agent (LLM call 3)** 💡: "I've recorded your request for 50 ergonomic office chairs as sales lead LEAD-1A2B3C4D (status: New) for follow-up by our sales team."
- **Persisted:** `current_lead_id = "LEAD-…"` in the graph state; the lead in MySQL.

### Example 7 — "What is the status of my sales inquiry?"

- **Prerequisite:** same session as Example 6.
- **Supervisor** 💡 → sales. **Sales Agent**: its instructions include "Sales lead most recently discussed: LEAD-…" (from the checkpointed state) → 💡 `get_lead_status({"lead_id": "LEAD-…"})` (or with no ID → list of the customer's latest 5 leads).
- **Python:** `tools.py 12b`: format check `^LEAD-[0-9A-F]{8}$` → `SELECT ... WHERE id = :lead AND user_id = :ctx.user_id`.
- **Result** 💡: `{"success": true, "lead_id": "LEAD-…", "status": "New", "product": "ergonomic office chairs", "quantity": 50, ...}` → 💡 "Your sales inquiry LEAD-… for 50 ergonomic office chairs has status New: it is recorded and waiting for follow-up."
- 3 LLM calls.

### Example 8 — "Can I cancel it?" (conversational memory)

- **Prerequisite:** same session as Examples 6–7.
- **Memory in action:** the checkpointer loads the earlier messages; `classification_input` gives the supervisor the previous assistant reply (about the lead), so "it" can be resolved to the **sales lead**. 💡 Routing → sales.
- **Sales Agent (LLM call 2)** sees the full conversation and "Sales lead most recently discussed: LEAD-…". It has **no tool that changes or deletes a lead**, and its prompt says "You cannot change a lead's status". 💡 Reply: "I can't cancel or change a sales inquiry here. LEAD-… stays recorded with status New; if you no longer need it, you can tell the sales team when they follow up."
- **No tool runs, MySQL unchanged.** 2 LLM calls.
- **Why a fresh session matters:** if an order was discussed earlier in the same session, `current_order_id` is also in the state; a misroute to Operations could interpret "it" as that order. Even then, nothing is cancelled without the formal yes/no approval.

---

## H. Prompt engineering and LLM calls

All prompt texts are in `prompts.py`. Techniques used: **role prompting** ("You are the Operations Agent"), **explicit rules**, **few-shot examples** (classification + routing), **structured output schemas**, **grounding rules** (answer only from passages, cite sources), **tool descriptions** that say when to use each tool, and **safety wording** (never claim money was sent).

### The prompts

| Prompt (`prompts.py`) | Purpose | Used by |
|---|---|---|
| `SYSTEM_PROMPT` (1) | Polite, never invent, ask for missing info | CLI `--respond` (`llm.get_support_response`) |
| `CLASSIFICATION_PROMPT` (2) | Categories (knowledge/operations/sales/other), intent, priority + 5 few-shot examples | CLI classifier (`llm.classify_query`); first half of the supervisor prompt |
| `SHARED_AGENT_RULES` (3) | Signed-in customer; never ask for user ID/password; ReAct steps; handoff rules; "tool results are the only source of truth" | Prepended to every specialist (`agent.build_instructions`) |
| `SUPERVISOR_PROMPT` (4) | Classification + routing rules for the three agents + 3 routing examples | `supervisor.route_request` |
| `SUPERVISOR_REPLY_PROMPT` (4a) | Greet / clarify / decline unrelated; no tools, so never state facts | `supervisor.direct_reply` |
| `CONSOLIDATION_PROMPT` (4b) | Combine answers; do not change facts; keep `Source:` lines | `supervisor.consolidate` |
| `KNOWLEDGE_AGENT_PROMPT` (5) | Always search first; answer only from passages; cite sources exactly; say "not available" when `found=false` | Knowledge Agent |
| `OPERATIONS_AGENT_PROMPT` (6) | Cancellation order (status → eligibility → cancel_order); never confirm in own words; refund wording; ticket escalation | Operations Agent |
| `SALES_AGENT_PROMPT` (7) | No prices/stock/checkout; collect requirements; create lead only when asked/agreed; cannot change status | Sales Agent |

Key excerpts:

```text
SUPERVISOR_PROMPT (routing part)
- knowledge: company policies and FAQs (refund, return, shipping and warranty rules, fees,
  timelines, payment methods). It searches the company documents.
- operations: the customer's own orders: tracking, cancellation, refund status, the payment
  of an order, support tickets and escalation to the support team.
- sales: new or bulk purchase inquiries: collecting the customer's requirements, creating
  sales leads (follow-up requests) and tracking existing sales leads.
Use more than one agent ONLY when the message really has parts for different agents.
Leave tasks empty for greetings, small talk and unrelated requests (category other).
```

```text
KNOWLEDGE_AGENT_PROMPT (grounding)
- For ANY policy question, call search_knowledge_base first.
- Answer ONLY from the passages returned by search_knowledge_base.
- End a knowledge answer with the sources you used: "Source: refund_policy.md (Refund Processing Times)".
- If the result has found=false ... say clearly that you do not have that information. Do not guess.
```

```text
OPERATIONS_AGENT_PROMPT (approval)
- For a cancellation: first call get_order_status, then check_cancellation_eligibility,
  and call cancel_order only if the order is eligible. Never ask the customer to confirm a
  cancellation in your own words: calling cancel_order makes the system ask the customer a
  formal yes/no question, and only that answer can cancel the order.
```

### How a specialist's system prompt is assembled (`agent.py 3`)

```
SHARED_AGENT_RULES
+ <the agent's own prompt>
+ "Your task in this request: <task from the supervisor or a handoff>"
+ "Already answered by other agents in this request (do not repeat it): ..."   (if any)
+ "Supervisor classification of the latest message: category=..., intent=..."
+ "Order most recently discussed: #<current_order_id>."                       (if any)
+ "Sales lead most recently discussed: <current_lead_id>."                      (if any)
```
Followed by the full conversation (`MessagesPlaceholder`), and the agent's tool definitions (via `bind_tools`).

### Every LLM call in the project

| # | Where | Input sent | Output expected | Backend does with it | When |
|---|---|---|---|---|---|
| 1 | `supervisor.route_request` (`supervisor.py 2`) | `SUPERVISOR_PROMPT` + latest message (+ previous reply) | `RoutingDecision` JSON | validates (Pydantic), `plan_tasks` | every new message |
| 2 | `agent.specialist_node` (`agent.py 8a`) | specialist instructions + conversation + its tools | text **or** `tool_calls` | runs tools / stores answer | each step of each active specialist |
| 3 | `supervisor.direct_reply` (`supervisor.py 6`) | `SUPERVISOR_REPLY_PROMPT` + conversation (no tools) | text | becomes the reply | only when no specialist worked |
| 4 | `supervisor.consolidate` (`supervisor.py 8`) | `CONSOLIDATION_PROMPT` + message + all reports | text | citations re-added; becomes the reply | only when ≥2 specialists answered |
| 5 | `llm.classify_query` (`llm.py 4`) | `CLASSIFICATION_PROMPT` + query | `CustomerQuery` JSON | `main.route_query` | CLI classifier mode only |
| 6 | `llm.get_support_response` (`llm.py 5`) | `SYSTEM_PROMPT` + query | text | printed | CLI `--respond` only |

**No LLM call** happens in: `dispatch_node`, `tools_node`, `ask_approval_node`, `human_approval_node`, `handle_error_node`, `rag.py`, `tools.py`, `approval.py`, or any REST endpoint other than `/chat`.

Representative structured output (routing, 💡):
```json
{"category": "operations", "intent": "refund_status_and_timeline", "priority": "medium",
 "tasks": [{"agent": "operations", "task": "Get the refund status of order 104"},
           {"agent": "knowledge", "task": "Find the refund processing time policy"}]}
```
Representative tool call (specialist, 💡): `AIMessage(content="", tool_calls=[{"name": "get_refund_status", "args": {"order_id": "104"}, "id": "..."}])`

---

## I. RAG pipeline

**Documents:** `knowledge_base/faq.md`, `refund_policy.md`, `return_policy.md`, `shipping_policy.md`, `warranty_policy.md` (Markdown with `#` title and `##` sections) → **42 chunks** ✅.

### Indexing time (startup, or `python rag.py`)

| Step | Function (`rag.py`) | Comment | What happens |
|---|---|---|---|
| 1 | `sync_knowledge_base` | 10 | Called by `app/main.py 1b` / `main.py 6` |
| 2 | `get_knowledge_base` → `get_collection` | 9, 6 | Opens `chroma_db/` (PersistentClient), collection `support_desk_kb`, cosine space, embedding function `ONNXMiniLM_L6_V2` (384 dimensions; downloaded once, ~80 MB) |
| 3 | `load_documents` | 2 | Reads every `.md`/`.txt` → `{"source": "refund_policy.md", "text": ...}` |
| 4 | `chunk_document` → `split_sections` | 5, 4 | Splits by `## ` heading so a chunk never mixes topics |
| 5 | `chunk_text` | 3 | Sliding window: `CHUNK_SIZE = 80` words, `CHUNK_OVERLAP = 20` words |
| 6 | `chunk_document` | 5a | Prefixes `"<Title> - <Section>"` to the text (helps search); ID = `source-index-sha256` (stable); metadata `source`, `title`, `section`, `chunk_index` |
| 7 | `build_index` | 7a–7c | Compares chunk IDs with ChromaDB: deletes stale ones, **embeds and adds only new ones**; unchanged chunks are skipped |

### Query time (Knowledge Agent)

| Step | Where | What happens |
|---|---|---|
| 1 | LLM (`agent.py 8a`) | Knowledge Agent writes the search query: `search_knowledge_base({"query": "How long do refunds take?"})` |
| 2 | `agent.tools_node` 9b → `tools.execute_tool` (16) | Permission + argument validation |
| 3 | `tools.search_knowledge_base_tool` (9) → `rag.search_knowledge_base` (11a) | Query must be non-empty text; trimmed to 500 characters |
| 4 | `rag.py 11b` | If the collection is empty, index now (normally done at startup) |
| 5 | `rag.retrieve` (8) | ChromaDB embeds the query with the **same** model and returns the `TOP_K = 4` nearest chunks; `similarity = 1 − cosine distance` |
| 6 | `rag.py 11c` | **Similarity filter:** keep chunks with similarity ≥ `MIN_SIMILARITY = 0.40`; none left → `found: false` ("do not guess") |
| 7 | `agent.tools_node` 9g | Result goes back to the LLM as a `ToolMessage` |
| 8 | LLM (`agent.py 8a`) | **Grounded generation:** answer only from the passages, with `Source:` lines; `found=false` → "I don't have that information" |
| 9 | `agent.knowledge_sources` (16a) | Sources listed in the API response (`sources`) |

`retrieve` (`rag.py 8`):
```python
results = collection.query(query_texts=[query], n_results=min(top_k, count),
                           include=["documents", "metadatas", "distances"])
hits.append({"source": f"{metadata['source']} ({metadata['section']})",
             "text": text, "similarity": round(1 - distance, 3)})
```

Command-line helpers: `python rag.py` (index changes), `python rag.py --rebuild` (from scratch), `python rag.py --search "question"` (show the top chunks with similarity).

---

## J. Database and memory architecture

Three separate stores, each with one job:

| Store | Technology | Holds | Survives restart |
|---|---|---|---|
| Business database | **MySQL** (`supportdesk`) | users, orders, refunds, tickets, chat_sessions, sales_leads | yes |
| Vector database | **ChromaDB** (`chroma_db/`) | knowledge base chunks + their vectors | yes (rebuildable) |
| Conversation memory | **SQLite** (`checkpoints.db`) | LangGraph checkpoints: messages + state per thread, paused approvals | yes |

### MySQL tables and relationships (`app/models.py`)

```
users (1) ──< (N) orders (1) ──< (N) tickets
  │                 │
  │                 └──── (0..1) refunds        (refunds.order_id is UNIQUE: max one refund per order)
  ├──< (N) tickets                              (a ticket also records which user opened it)
  ├──< (N) chat_sessions ──► thread_id ──► checkpoints.db (LangGraph thread)
  └──< (N) sales_leads
```

| Table / model | Key columns | Notes |
|---|---|---|
| `users` / `User` (1) | id, email (unique), full_name, hashed_password, is_active | Argon2 hash only |
| `orders` / `Order` (2) | id (public order number), user_id FK, item, status, estimated_delivery, amount, payment_method, payment_status | CHECK constraints on status (`Pending/Shipped/Delivered/Cancelled`) and payment status (`Paid/Unpaid/Refund Pending/Refunded`) |
| `tickets` / `Ticket` (3) | id `TKT-XXXXXXXX`, user_id, order_id, issue, status | `Open/In Progress/Closed` |
| `refunds` / `Refund` (4) | id `RFD-XXXXXXXX`, order_id (UNIQUE), amount, payment_method, status, reason, created_at, completed_at | `Initiated → Processing → Completed`; simulated |
| `chat_sessions` / `ChatSession` (5) | id (public, random), user_id, thread_id (unique) | Who owns which LangGraph thread |
| `sales_leads` / `SalesLead` (6) | id `LEAD-XXXXXXXX`, user_id, product, quantity, requirements, status | `New/In Progress/Closed`; simulated |

All foreign keys use `ON DELETE CASCADE`. Amounts are `Numeric(10,2)` (`Decimal`, never float) and returned as text (`"24.99"`).

### SQLAlchemy and Alembic

- **SQLAlchemy models** (`app/models.py`) describe the tables as Python classes; `app/database.py` provides `SessionLocal` (one session = one unit of work) and `get_db` (one session per HTTP request, rolled back on error, always closed).
- **Alembic migrations** (`alembic/versions/`) create the same tables in MySQL, in order: `0001` users/orders/tickets → `0002` payment columns + refunds → `0003` chat_sessions → `0004` sales_leads. `alembic/env.py` takes the URL from `.env`. A test (`test_database.py`) checks that migrations and models match exactly.

### Demo data (`sample_data.py`, `seed.py`)

| Order | Owner | Status | Amount | Method | Payment | Refund | Good for |
|---|---|---|---|---|---|---|---|
| 101 | Alice | Shipped | 29.99 | Visa | Paid | – | cannot cancel |
| 102 | Alice | Pending | 24.99 | Mastercard | Paid | – | tracking, cancel → refund |
| 103 | Alice | Delivered | 89.00 | PayPal | Paid | – | tickets, returns |
| 104 | Alice | Cancelled | 39.50 | Visa | Refunded | RFD-DEMO0104 Completed | finished refund |
| 105 | Alice | Pending | 149.99 | Apple Pay | Paid | – | cancel → refund |
| 106 | Alice | Pending | 14.99 | PayPal | **Unpaid** | – | cancel → no refund |
| 201 | Bob | Shipped | 79.99 | American Express | Paid | – | cross-customer checks |
| 202 | Bob | Pending | 59.99 | Google Pay | Paid | – | |
| 203 | Bob | Delivered | 45.00 | Visa | Paid | – | |
| 204 | Bob | Cancelled | 69.99 | Mastercard | Refund Pending | RFD-DEMO0204 Processing | refund in progress |

### Conversation sessions, thread IDs and checkpoints

```
POST /chat (session_id = "aB3...")      MySQL chat_sessions           checkpoints.db
   │                                    ┌───────────────────────┐     ┌──────────────────────────────┐
   └── get_session(user, session_id) ──►│ id: aB3...            │     │ thread 9f2c...               │
                                        │ user_id: 1 (Alice)    │     │  checkpoint after supervisor │
                                        │ thread_id: 9f2c... ───┼────►│  checkpoint after dispatch   │
                                        └───────────────────────┘     │  ... (state after every node)│
                                                                      └──────────────────────────────┘
```

- The **session ID** is public (returned to the client); the **thread ID** is never exposed.
- Ownership is checked on the session row; the checkpointer only sees thread IDs.
- `memory.read_conversation` (`memory.py 5a`) shows only customer/assistant texts (tool steps hidden) for `GET /chat/sessions/{id}`.
- `DELETE /chat/sessions/{id}` deletes the row **and** the thread's checkpoints (`memory.delete_thread`).

### Shared agent state (`schemas.SupportState`, `schemas.py 6`)

| Group | Fields | Lifetime |
|---|---|---|
| Conversation (6a) | `messages` (append-only reducer) | whole session |
| Classification (6b) | `query`, `category`, `intent`, `priority` | reset each turn |
| Context (6c) | `current_order_id`, `current_lead_id` | **kept between turns** ("cancel it") |
| Coordination (6d) | `pending_tasks`, `completed_tasks`, `active_agent`, `active_task`, `agent_runs`, `handoff_count` | reset each turn |
| Turn data (6e) | `turn_start`, `tool_results`, `iteration_count`, `reply`, `error` | reset each turn |
| Approval (6f) | `pending_approval` | until yes/no/withdrawn |

The **`ToolContext`** (db session, user_id, session_id) is **not** part of the state: it is passed as LangGraph *runtime context*, so identity is never saved in checkpoints and never written by the LLM.

---

## K. API endpoints and security

Swagger UI: `http://127.0.0.1:8000/docs`. All endpoints except `/health`, `/auth/register` and `/auth/login` require `Authorization: Bearer <JWT>`.

| Method | Path | Purpose | Notes |
|---|---|---|---|
| GET | `/health` | Server alive | public |
| POST | `/auth/register` | Create account | JSON `{email, full_name, password(8–128)}` → 201; 409 duplicate email |
| POST | `/auth/login` | Get JWT | **form** `username`=email, `password` → `{access_token, token_type, expires_in}`; 401 same message for any failure |
| GET | `/auth/me` | Own profile | |
| POST | `/chat` | Send a message to the assistant | `{message, session_id?}` → `ChatResponse`; 404 foreign/unknown session; 429 rate limit / session limit; 503 LLM unavailable |
| GET | `/chat/sessions` | Own sessions | message count, awaiting_approval |
| GET | `/chat/sessions/{id}` | One session's history | 404 if not yours |
| DELETE | `/chat/sessions/{id}` | Delete session + memory | 204 |
| GET | `/orders` | Own orders | |
| GET | `/orders/{id}` | Track an order | 404 if missing or not yours |
| POST | `/orders/{id}/cancel` | Cancel directly (calling it **is** the confirmation) | 409 if not Pending; returns refund |
| GET | `/orders/{id}/refund` | Refund of an order | 404 if none |
| GET | `/tickets` · POST `/tickets` · GET `/tickets/{id}` | Own tickets / open one | POST `{order_id, issue}` → 201 |
| GET | `/refunds` · `/refunds/{id}` | Own refunds | ownership via the order |
| GET | `/sales/leads` · `/sales/leads/{id}` | Own sales leads (**read-only**) | no endpoint changes a lead |

Tool error → HTTP status (`app/dependencies.py 1`): `invalid_input` 422, `not_found` 404, `not_eligible` 409, `database_error` / `tool_error` 503, others 400.

**Example — chat request/response** (💡 reply text):
```http
POST /chat
Authorization: Bearer eyJhbGciOiJIUzI1NiIs...
Content-Type: application/json

{"message": "What is the status of my order 102?"}
```
```json
{
  "session_id": "q1W2e3R4t5Y6u7I8o9P0aA",
  "reply": "Your order #102 (USB-C Charger) is Pending and should arrive on January 3, 2027.",
  "awaiting_approval": false,
  "pending_order_id": null,
  "tools_used": ["get_order_status"],
  "agents_used": ["operations"],
  "sources": []
}
```

### Security measures

| Measure | How | Where |
|---|---|---|
| Password hashing | Argon2id (salted, memory-hard); dummy-hash check for unknown emails (no timing leak) | `app/security.py 1, 3–5` |
| Authentication | JWT HS256, `exp` + `sub` required, `type="access"`, only HS256 accepted (no `alg=none`); secret ≥ 32 chars from `.env` | `app/security.py 6–8`, `app/config.py 7` |
| Identity never from the LLM | `user_id` comes from the JWT → `ToolContext`; `ctx` is an `InjectedToolArg` hidden from Gemini; no tool has a `user_id` argument | `app/dependencies.py 3`, `tools.py 2, 13` |
| Ownership validation | Every query filters by `user_id`; foreign records get the **same** "not found" as missing ones | `tools.py 3c, 12b`, routers, `app/sessions.py 2` |
| Session isolation | Session looked up by (id, user_id); per-session lock; approvals bound to user + session | `app/sessions.py`, `app/routers/chat.py 1b` |
| Tool permissions | Bound per agent **and** re-checked in the backend for the active agent | `specialists.py 6, 7`, `agent.py 9b` |
| Safe tool execution | Registry lookup only (no `eval`); argument names validated; Pydantic types; exceptions → rollback + generic error | `tools.py 14–16` |
| Approval checks | Cancel only via formal approval: exact yes/no, bound to action+order+user+session+Operations, one use, re-validated, row lock | `approval.py`, `agent.py 12`, `tools.py 6a` |
| Informal confirmation fix | If the LLM asks "do you want me to cancel…?" itself, a formal approval is created instead | `agent.py 8f`, `approval.py 8` |
| Duplicate prevention | Same successful ticket/lead/search call never repeated in a turn; open lead for the same product reused; one refund per order (code + UNIQUE constraint); one cancellation per step | `agent.py 4, 9d`, `tools.py 11b, 6c`, `app/models.py 4` |
| Transactions | Success reported only after commit; cancellation + refund in one commit | `tools.py 3g, 6d` |
| Secrets | Only in `.env` (git-ignored); `.env.example` has placeholders; internal errors only in the server log | `app/config.py` |
| Simulated money | No payment provider; refunds/leads are records; wording never claims money was sent | `tools.py 1a`, prompts |

---

## L. Setup, execution and testing (Windows)

Run all commands in **PowerShell from the project folder**.

### 1. Virtual environment and dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. MySQL database and user
MySQL Server 8 must be running (`Get-Service MySQL80`). Open the client as root:
```powershell
& "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysql.exe" -u root -p
```
```sql
CREATE DATABASE IF NOT EXISTS supportdesk CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'supportdesk_user'@'localhost' IDENTIFIED BY 'choose_a_strong_password';
GRANT ALL PRIVILEGES ON supportdesk.* TO 'supportdesk_user'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

### 3. Environment variables
```powershell
Copy-Item .env.example .env
notepad .env
```
| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | your key from Google AI Studio (never share it) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` (default) |
| `DATABASE_URL` | `mysql+pymysql://supportdesk_user:<password>@localhost:3306/supportdesk?charset=utf8mb4` (URL-encode special characters) |
| `JWT_SECRET_KEY` | generate: `python -c "import secrets; print(secrets.token_urlsafe(64))"` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` |
| `CHECKPOINT_DB_PATH` | optional, default `checkpoints.db` |

### 4. Migrations, demo data, knowledge base
```powershell
alembic upgrade head        # creates/updates the tables; "alembic current" should show 0004 (head)
python seed.py              # demo users, orders, refunds (safe to run repeatedly)
python seed.py --reset      # restore demo orders/refunds, remove test refunds and the demo users' leads
python rag.py               # optional: index the knowledge base (the server also does it at startup)
```
Demo logins: `alice@example.com` / `AlicePass123!` (orders 101–106), `bob@example.com` / `BobPass123!` (orders 201–204). These are public demo passwords for local use only.

### 5. Run
```powershell
uvicorn app.main:app --reload       # API on http://127.0.0.1:8000, Swagger UI at /docs
python main.py                      # classify + route one query
python main.py --respond            # ... and reply
python main.py --agent              # chat in the terminal (log in first)
```
Run a **single** Uvicorn worker (checkpoints and session locks are per process).

### 6. Automated tests (no API key, no MySQL, no internet calls)
```powershell
python -m unittest discover -s tests -t . -v    # all 205 tests
python -m unittest tests.test_multi_agent -v     # one file
```
`tests/__init__.py` points `DATABASE_URL` and `CHECKPOINT_DB_PATH` at temporary SQLite files and empties the Gemini key **before** the app is imported, so your MySQL data and `checkpoints.db` are never touched. The LLM is a scripted `FakeLLM` (`tests/helpers.py`) inside the **real** graph. Optional: set `TEST_DATABASE_URL` to a separate MySQL database whose name contains `test`.

| Test file | Tests | Covers |
|---|---|---|
| `test_schemas.py` | 5 | Structured output validation, CLI routing |
| `test_tools.py` | 19 | Tools, ownership, validation, commit failures, registry |
| `test_agent.py` | 26 | ReAct loop, tool binding, memory, approval, LLM errors |
| `test_graph.py` | 25 | Nodes/edges, checkpoints across restart, interrupts, confirmation fix |
| `test_multi_agent.py` | 31 | Routing, permissions, collaboration, handoffs, limits, sales leads |
| `test_rag.py` | 26 | Chunking, indexing, retrieval quality, Knowledge Agent |
| `test_refunds.py` | 20 | Simulated refunds, atomic cancel + refund, duplicates |
| `test_api_auth.py` | 12 | Register, login, forged/expired/`alg=none` tokens |
| `test_api_chat.py` | 20 | Chat API, session/approval isolation, persistence |
| `test_api_orders_tickets.py` | 11 | Orders/tickets endpoints, 404/409/503 |
| `test_database.py` | 10 | Constraints, cascades, seed idempotency, migrations = models |

### 7. Manual test in Swagger UI
0. For a clean start: `python seed.py --reset` (restores orders 102, 105, 106 to Pending).
1. Open `/docs` → **Authorize** → username `alice@example.com`, password `AlicePass123!`.
2. `POST /chat` `{"message": "What is the status of my order 102?"}` → note `session_id`.
3. `POST /chat` `{"message": "Please cancel my order 106", "session_id": "<id>"}` → `awaiting_approval: true`.
4. `POST /chat` `{"message": "yes", "session_id": "<id>"}` → cancelled, no refund (unpaid). `GET /orders/106` confirms.
5. New session: `"What is your return policy?"` → `sources` filled.
6. New session: `"I want to purchase 50 ergonomic office chairs. Please arrange a sales follow-up."` → `GET /sales/leads`.
7. Security: `GET /orders/201` as Alice → 404. Log in as Bob and use Alice's `session_id` → 404.
8. Reset afterwards: `python seed.py --reset`.

Free-tier note: every chat message costs 2–6 Gemini calls (Section G). If the quota is reached, `/chat` returns **429** with a readable message.

---

## M. Limitations and future scope

### Current limitations

**Simulated business processes**
- **Payments and refunds are simulated.** No payment provider is called; a refund is a database row. Refunds created by cancellations stay `Initiated` — nothing moves them to `Processing`/`Completed`.
- **Sales follow-up is simulated.** A lead is only a record: no email, no CRM, no salesperson is notified, and no endpoint changes a lead's status.
- **Tickets** are records only; no support team interface.
- Only full refunds of cancelled Pending orders are executed; return refunds and fees are only *described* by the knowledge base.

**Agent behaviour**
- **Approval replies must be exact** (`yes`, `y`, `yes please`, `confirm`, `approve`, `go ahead` / `no`, `n`, `no thanks`, `don't`, `do not`, `keep it`, `stop`). "Yes, confirm the cancellation." withdraws the approval and the question is asked again (Example 4).
- The informal-confirmation fix is **keyword based**.
- **Routing quality depends on Gemini.** Plans are validated, but a wrong route is only softened by handoffs.
- Specialists run **sequentially**; multi-part messages need more LLM calls.
- The consolidated reply is written by the LLM; only `Source:` lines are re-checked by code.
- RAG grounding is enforced by the **prompt**; retrieval depends on the query the LLM writes; fixed `TOP_K = 4` and `MIN_SIMILARITY = 0.40`; small English-only embedding model; Markdown/text only.
- The duplicate guard for tickets is per turn; leads are de-duplicated by exact product text.

**Infrastructure**
- **Single process:** SQLite checkpoints and in-memory session locks. Conversation history is never trimmed and every checkpoint is kept.
- No refresh tokens, logout, rate limiting, account lockout, email verification or admin roles. Use HTTPS outside your own machine.
- Tests use a fake LLM and SQLite by default; they prove the logic, not Gemini's real wording or routing quality.

### Future scope (not implemented)
- Real payment provider and refund status updates (webhooks, background jobs).
- Real notifications for leads and tickets (email, CRM), and a staff/admin interface.
- More flexible but safe approval understanding (e.g. a structured yes/no classifier with a confirmation step).
- Parallel specialist execution; conversation summarisation/trimming.
- Hybrid search (keyword + vector), re-ranking, PDF ingestion, multilingual embeddings.
- Shared checkpointer (Postgres/Redis) for multiple workers; containerised deployment; monitoring and tracing.
- Refresh tokens, rate limiting, roles.

---

## N. Quick revision and interview summary

### The project in ~60 seconds

> SupportDesk AI is a multi-agent customer support backend. A customer logs in with JWT and chats through `POST /chat`. A LangGraph workflow runs a **supervisor** that uses Gemini with **structured output** to classify the message and pick specialists. The **Knowledge Agent** answers policy questions with **RAG** over company documents stored in ChromaDB with local embeddings. The **Operations Agent** handles orders, refunds and tickets in MySQL, and the **Sales Agent** records sales leads. Agents call **tools** — but the Python backend validates every call, checks ownership and per-agent permissions, and never lets the LLM choose the user. Cancelling an order uses **human-in-the-loop**: the graph pauses with `interrupt()` until the customer says yes. Conversation state is **checkpointed** in SQLite, so memory and pending approvals survive restarts. Payments, refunds and leads are simulated. 205 automated tests run without any API key.

### Execution flow in a nutshell

```
HTTP POST /chat → JWT → ToolContext → chat session → thread_id
→ run_turn: new turn or resume
→ supervisor (LLM: classify + route) → dispatch
→ specialist (LLM: answer or tool calls) ⇄ tools (Python: permission, validation, MySQL/ChromaDB)
→ [cancel? approval → interrupt → yes/no → cancel_order]
→ next specialist / final_response (LLM only if 0 or ≥2 reports)
→ checkpoint saved → JSON response
```

### Core Agentic AI concepts implemented

Structured output · prompt engineering · tool calling · ReAct loop · RAG · multi-agent supervisor pattern · specialist agents · agent handoffs · shared state · conditional routing · execution limits · persistent memory (checkpointing) · human-in-the-loop (interrupt/resume) · guardrails in code (permissions, ownership, approvals) · graceful LLM error handling.

### Most important files and functions to study (in this order)

1. `agent.py` — `run_turn` (16c), `build_graph` (15), `supervisor_node` (6), `specialist_node` (8), `tools_node` (9), `human_approval_node` (12)
2. `supervisor.py` — `route_request` (2), `plan_tasks` (3a), `request_handoff` (5), `consolidate` (8)
3. `specialists.py` — `SPECIALISTS` (2), `bind_specialist_models` (6), `is_tool_allowed` (7)
4. `tools.py` — `find_order` (3c), `cancel_order` (6), `create_sales_lead` (11), `TOOL_REGISTRY` (14), `execute_tool` (16)
5. `approval.py` — `request_cancellation_approval` (3), `execute_approved_cancellation` (6)
6. `rag.py` — `build_index` (7), `retrieve` (8), `search_knowledge_base` (11)
7. `prompts.py`, `schemas.py`, `llm.py`, `memory.py`
8. `app/routers/chat.py` (`chat`), `app/security.py`, `app/dependencies.py`

### LLM responsibilities vs backend responsibilities

| LLM (Gemini) | Backend (Python) |
|---|---|
| Understands the message, classifies it | Validates the classification schema |
| Chooses which agents should work | Enforces one task per agent, run/handoff limits |
| Chooses tools and writes arguments | Checks permission, argument names/types, ownership |
| Writes the search query | Embeds, searches, filters by similarity |
| Writes the answer from tool results | Executes tools, commits transactions, generates IDs |
| Asks to cancel (calls `cancel_order`) | Creates the approval, asks the fixed question, cancels only after "yes" |
| Combines several answers | Re-adds missing citations, handles failures |

### Important architectural decisions

| Decision | Reason |
|---|---|
| One model, specialists = prompt + tool binding | Simple, cheap; specialisation through configuration |
| Classification and routing in one structured call | Saves an LLM call per message |
| Sequential (not parallel) specialists | Later agents see earlier answers; easier to reason about and test |
| One shared tools node | Permissions, duplicates, approvals enforced in one place |
| `ToolContext` as runtime context, not state | Identity never stored in checkpoints or written by the LLM |
| Cancellation behind `interrupt()` | Risky actions need a human; the graph can pause across HTTP requests |
| Same tool functions for REST and chat | Identical security rules everywhere |
| Local embeddings + ChromaDB | Free, offline, no API key for retrieval |
| SQLite checkpointer + MySQL session table | Memory survives restarts; MySQL says who owns which thread |
| Fake LLM in tests | Free, fast, deterministic tests of the real graph |

### Interview questions with short answers

1. **What makes this "agentic"?** The LLM decides the next step (agents, tools, arguments) in a loop and acts through tools, instead of producing one answer.
2. **Why a supervisor?** One place to classify and plan; each specialist gets a focused prompt and a small tool set, which improves accuracy and security.
3. **How does tool calling work?** The tool definitions (name, description, JSON schema) are bound to the model. Gemini returns a tool call; the tools node validates and runs the Python function and sends the result back as a `ToolMessage`.
4. **Can the LLM access another customer's data?** No. `user_id` comes from the JWT; the tools have no `user_id` argument; every query filters by owner.
5. **What if the LLM calls a tool of another agent?** The model isn't bound to it, and the tools node refuses it anyway (`not_permitted`).
6. **How is an infinite loop prevented?** `MAX_ITERATIONS = 5`, `MAX_AGENT_RUNS = 3`, `MAX_HANDOFFS = 2`, no repeat handoffs, `RECURSION_LIMIT = 60`.
7. **How does human approval work?** `cancel_order` only creates a `PendingApproval`; `interrupt()` pauses the graph; the next message resumes it; only an exact "yes" from the same user and session runs the cancellation after re-checking.
8. **Where is memory stored?** LangGraph checkpoints in SQLite, keyed by thread ID; MySQL maps session → thread → owner.
9. **What is RAG and why?** Retrieve relevant document chunks and let the LLM answer only from them, so policies are not invented and sources can be cited.
10. **How are chunks created?** Split by `##` section, then 80-word windows with 20-word overlap, prefixed with title and section.
11. **How is relevance decided?** Cosine similarity of 384-dim MiniLM embeddings; top 4, filtered at ≥ 0.40.
12. **Why structured output?** Guaranteed machine-readable decisions validated by Pydantic; invalid output is caught instead of breaking routing.
13. **What happens when Gemini is down?** The error is stored, `handle_error` removes the half-finished turn from memory, and the API returns 429/503 with a readable message.
14. **How are duplicate tickets/leads/refunds avoided?** Per-turn duplicate guard, open-lead reuse, one refund per order (code + UNIQUE constraint), row locking during cancellation.
15. **What's the difference between LangChain and LangGraph here?** LangChain talks to the model (prompts, messages, structured output, tool binding); LangGraph orchestrates the workflow (nodes, edges, state, loops, interrupts, checkpoints).
16. **Why is the approval question written by code, not the LLM?** So the wording is exact (order, refund amount) and cannot be manipulated or misphrased.
17. **How do you test without an API key?** A fake LangChain chat model returns scripted decisions inside the real graph; temporary SQLite replaces MySQL.
