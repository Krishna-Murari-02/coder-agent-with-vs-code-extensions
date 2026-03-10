# Loveable Clone — Open-Source AI App Builder

An open-source alternative to [Loveable.ai](https://loveable.dev) that runs 100% on your local machine. One prompt generates a complete full-stack application — routed pages, API endpoints, working components, dev server running — all from a single sentence.

No cloud. No subscription. No data leaving your machine.

---

## How It Works

A multi-agent pipeline powered by **LangGraph + Claude**:

```
Router → Planner → Architect → Coder (fan-out workers) → Merger → Verify-Fix Loop → Finalizer
```

- **Router Agent** — Classifies intent (generate new project vs. act on existing)
- **Planner Agent** — Deep-thinking product designer that generates project plan (name, tech stack, features, file structure)
- **Architect Agent** — Breaks down the plan into ordered implementation tasks with dependencies
- **Coder Workers** — Fan-out parallel workers that execute tasks using 28 tools
- **Verify-Fix Loop** — Starts dev server, checks for errors, auto-fixes until build is healthy
- **Finalizer** — Generates final project report

Auto-detects frameworks: Next.js, Vite, React, Django, Flask, Express, and more.

---

## Project Structure

```
├── langgraph-coder/                # FastAPI backend (multi-agent pipeline)
│   ├── main.py                     # API endpoints + SSE streaming
│   ├── graph.py                    # LangGraph StateGraph + subgraphs
│   ├── nodes.py                    # All agent node implementations
│   ├── schemas.py                  # Pydantic models + ProjectState
│   ├── tools.py                    # 28 LangChain tools
│   ├── prompts.py                  # System prompts for each agent
│   ├── error_detection.py          # Error keyword detection
│   ├── pyproject.toml              # Python dependencies
│   └── .env.example                # Environment variable template
│
├── src/                            # VS Code extension source
│   ├── extension.js                # Extension entry point
│   ├── providers/
│   │   ├── ChatPanelManager.js     # Webview panel + streaming
│   │   └── ChatViewProvider.js     # Tree view provider
│   ├── services/
│   │   └── AgentApiService.js      # SSE streaming API client
│   └── utils/
│       └── nonce.js
│
├── media/                          # Webview UI assets
│   ├── chat.js                     # Chat UI logic
│   ├── chat.css                    # Chat styling
│   └── marked.min.js               # Markdown renderer
│
├── package.json                    # Extension manifest
└── esbuild.mjs                    # Build config
```

---

## Prerequisites

- **Python** >= 3.11
- **Node.js** >= 18
- **npm**
- **Git**
- An **Anthropic API key** (Claude) — the backend uses Claude Sonnet by default
  - Optionally: OpenAI API key if you switch models

---

## Setup & Run

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/loveable-clone.git
cd loveable-clone
```

### Step 2: Set Up the Backend

```bash
cd langgraph-coder
```

**Create a virtual environment:**

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
```

**Install dependencies:**

Using [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync
```

Or using pip:

```bash
pip install -e .
```

**Create a `.env` file:**

```bash
cp .env.example .env
```

Edit `.env` and add your API key(s):

```env
OPENAI_API_KEY=sk-your-openai-key-here
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here
```

> **Note:** The backend uses Claude Sonnet (`claude-sonnet-4-5-20250514`) by default. You can override models via environment variables:
> - `LLM_THINKER_MODEL` — for planning/architecture (default: `claude-sonnet-4-5-20250514`)
> - `LLM_CODER_MODEL` — for code generation (default: `claude-sonnet-4-5-20250514`)
> - `LLM_QUICK_MODEL` — for classification/routing (default: `claude-haiku-4-5-20251001`)

**Start the backend server:**

```bash
uvicorn main:app --reload --port 8000
```

You should see:

```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Started reloader process
```

**Verify it's running:**

```bash
curl http://localhost:8000/health
```

### Step 3: Set Up the VS Code Extension

Open a **new terminal** (keep the backend running):

```bash
cd ..   # back to project root
```

**Install Node dependencies:**

```bash
npm install
```

**Build the extension:**

```bash
npm run compile
```

### Step 4: Run the Extension in VS Code

1. Open the project folder in VS Code
2. Press **F5** (or go to Run → Start Debugging)
3. A new VS Code window (Extension Development Host) will open
4. Click the **Agent Chat** icon in the activity bar (left sidebar)
5. The chat panel opens — start typing your prompt!

---

## Configuration

Open VS Code Settings (`Cmd+,` or `Ctrl+,`) and search for `agentChat`:

| Setting | Default | Description |
|---------|---------|-------------|
| `agentChat.apiEndpoint` | `http://localhost:8000/api/chat` | Backend API URL |
| `agentChat.apiKey` | *(empty)* | Optional Bearer token for auth |
| `agentChat.modelId` | *(empty)* | Optional model ID to send with requests |

---

## API Endpoints

The backend exposes these endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat` | Chat with streaming (SSE) |
| `POST` | `/api/generate` | Generate a project (SSE) |
| `GET`  | `/api/pending-question` | Long-poll for agent questions |
| `POST` | `/api/answer` | Answer agent's question |
| `GET`  | `/health` | Health check |

### Quick Test with curl

```bash
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Build a todo app with Next.js and Tailwind CSS", "projectDir": "/tmp/test-project"}'
```

---

## Example Prompts

- *"Build a real-time project management dashboard with Kanban boards, drag-and-drop tasks, and analytics charts"*
- *"Create an e-commerce store with product listing, cart, checkout, and Stripe integration"*
- *"Build a social media app with user profiles, posts, comments, and real-time notifications"*
- *"Create a portfolio website with blog, project showcase, and contact form"*

---

## Agent Tools (28 Tools)

**File Operations:** write_file, read_file, edit_file, delete_file, rename_file, list_files, find_files, search_files, create_directory

**Shell & Dev Server:** run_cmd, start_dev_server, stop_server, check_project, get_current_directory

**Web & Browser:** web_search, fetch_url, open_in_browser, check_browser, download_image, read_server_log

**Git:** git_init, git_status, git_add, git_commit, git_diff, git_log

**User Interaction:** ask_user

---

## Integrate with Any IDE

The VS Code extension is included out of the box, but the **backend is a standalone REST API with SSE streaming**. You can build a plugin/extension for any IDE:

- **JetBrains** (IntelliJ, WebStorm, PyCharm)
- **Neovim / Vim**
- **Cursor**
- **Sublime Text**
- **Any editor** that can make HTTP requests and parse SSE

Just point your client to `http://localhost:8000/api/chat` and handle the SSE stream.

---

## Tech Stack

- **Backend:** FastAPI, LangGraph, LangChain, Python
- **LLM:** Claude Sonnet/Haiku (Anthropic) — configurable to OpenAI
- **Streaming:** Server-Sent Events (SSE)
- **Agent Pattern:** ReAct with fan-out workers, verify-fix subgraph, auto-recovery
- **Checkpointing:** MemorySaver for session persistence & conversation memory
- **Extension:** VS Code Webview API, esbuild
- **UI:** marked.js for markdown rendering

---

## Contributing

Contributions are welcome! If you find a bug, have an idea, or want to improve something:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is open source. Feel free to use, modify, and distribute.
# coder-agent-with-vs-code-extensions
