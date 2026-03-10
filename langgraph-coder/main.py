"""
FastAPI server for the LangGraph Coder Agent.
Same API contract as the original (POST /api/chat, POST /api/generate, SSE streaming).
"""

import json
import logging
import uuid
import warnings
from typing import AsyncIterator

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("langgraph_coder")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from tools import init_project_root, get_system_info, _user_question_queue, _user_answer_queue
from graph import app as agent_graph

_ = load_dotenv()

SYSTEM_INFO = get_system_info()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════
# Request Models
# ═══════════════════════════════════════════════════════════════════

class UserPromptRequest(BaseModel):
    prompt: str
    projectDir: str | None = None


class ChatRequest(BaseModel):
    message: str
    conversationHistory: list = []
    model: str | None = None
    projectDir: str | None = None


class AnswerRequest(BaseModel):
    answer: str


# ═══════════════════════════════════════════════════════════════════
# SSE Streaming — Generate endpoint (structured events)
# ═══════════════════════════════════════════════════════════════════

async def stream_agent_events(user_prompt: str, project_dir: str = None) -> AsyncIterator[str]:
    """Stream agent execution events as SSE."""
    try:
        init_project_root(project_dir)
        yield f"data: {json.dumps({'type': 'start', 'message': 'Starting project generation...'})}\n\n"

        thread_id = str(uuid.uuid4())
        async for event in agent_graph.astream(
            {
                "user_prompt": user_prompt,
                "project_dir": project_dir,
                "conversation_history": [],
                "system_info": SYSTEM_INFO,
            },
            {"recursion_limit": 150, "configurable": {"thread_id": thread_id}},
        ):
            for node_name, node_output in event.items():
                event_data = {
                    "type": "node",
                    "node": node_name,
                    "data": {},
                }

                if "current_stage" in node_output:
                    event_data["stage"] = node_output["current_stage"]

                # ─── verify_fix subgraph: only emit verdict + final response ───
                if node_name == "verify_fix":
                    if "verdict" in node_output:
                        event_data["data"]["verdict"] = node_output["verdict"]
                    if node_output.get("status") == "DONE":
                        event_data["type"] = "complete"
                        event_data["message"] = node_output.get("response", "Project generation completed!")
                    yield f"data: {json.dumps(event_data)}\n\n"
                    continue

                if node_name == "planner" and "plan" in node_output and node_output["plan"]:
                    plan = node_output["plan"]
                    event_data["data"] = {
                        "project_name": plan.name,
                        "description": plan.description,
                        "tech_stack": plan.techstack,
                        "features": plan.features,
                        "files": [{"path": f.path, "purpose": f.purpose} for f in plan.files],
                    }

                if node_name == "architect" and "task_plan" in node_output and node_output["task_plan"]:
                    task_plan = node_output["task_plan"]
                    event_data["data"] = {
                        "total_steps": len(task_plan.tasks),
                        "steps": [
                            {"file": t.filepath, "description": t.description}
                            for t in task_plan.tasks
                        ],
                    }

                if node_name == "coder_worker" and "completed_files" in node_output:
                    event_data["data"]["completed_files"] = node_output["completed_files"]

                if "current_file" in node_output:
                    event_data["data"]["current_file"] = node_output["current_file"]
                    event_data["data"]["progress"] = node_output.get("progress", "")

                if node_name in ("runner", "verifier", "fixer") and "verdict" in node_output:
                    event_data["data"]["verdict"] = node_output["verdict"]

                if node_name == "action_agent" and node_output.get("status") == "DONE":
                    event_data["type"] = "complete"
                    event_data["message"] = node_output.get("action_result", "Action completed!")

                yield f"data: {json.dumps(event_data)}\n\n"

        yield f"data: {json.dumps({'type': 'done', 'message': 'All tasks completed successfully!'})}\n\n"

    except Exception as e:
        logger.error("stream_agent_events failed: %s", e, exc_info=True)
        error_msg = str(e)
        if len(error_msg) > 300:
            error_msg = error_msg[:300] + "..."
        yield f"data: {json.dumps({'type': 'error', 'message': error_msg, 'recoverable': True})}\n\n"
        yield "data: [DONE]\n\n"


# ═══════════════════════════════════════════════════════════════════
# SSE Streaming — Chat endpoint (compact events for VSCode)
# ═══════════════════════════════════════════════════════════════════

async def stream_chat_events(
    user_prompt: str,
    project_dir: str = None,
    conversation_history: list = None,
) -> AsyncIterator[str]:
    """Stream agent execution as rich SSE events showing the agent's thinking process."""
    try:
        init_project_root(project_dir)

        def _emit(text: str) -> str:
            return f"data: {json.dumps({'content': text})}\n\n"

        thread_id = str(uuid.uuid4())
        async for event in agent_graph.astream(
            {
                "user_prompt": user_prompt,
                "project_dir": project_dir,
                "conversation_history": conversation_history or [],
                "system_info": SYSTEM_INFO,
            },
            {"recursion_limit": 150, "configurable": {"thread_id": thread_id}},
        ):
            for node_name, node_output in event.items():

                # ─── Router: show what the agent decided ───
                if node_name == "router" and "intent" in node_output:
                    intent = node_output["intent"]
                    if intent == "generate":
                        yield _emit(
                            "## Analyzing Request\n\n"
                            "> Creating a new project from scratch...\n\n"
                        )
                    else:
                        yield _emit(
                            "## Analyzing Request\n\n"
                            "> Working with the existing project...\n\n"
                            "Running diagnostics, executing tools, and verifying results. "
                            "This may take a moment.\n\n"
                        )

                # ─── Planner: show the full plan with features ───
                elif node_name == "planner" and "plan" in node_output and node_output["plan"]:
                    plan = node_output["plan"]
                    text = f"## Project Plan: **{plan.name}**\n\n"
                    text += f"| Property | Value |\n|----------|-------|\n"
                    text += f"| **Tech Stack** | `{plan.techstack}` |\n"
                    text += f"| **Description** | {plan.description} |\n"
                    text += f"| **Location** | `{plan.project_root}` |\n"
                    text += f"| **Files** | {len(plan.files)} |\n\n"
                    text += "### Features\n\n"
                    for feat in plan.features:
                        text += f"- {feat}\n"
                    text += "\n### Project Structure\n\n"
                    text += "| File | Purpose |\n|------|--------|\n"
                    for f in plan.files[:12]:
                        short = f.path.split("/")[-1]
                        text += f"| `{short}` | {f.purpose} |\n"
                    if len(plan.files) > 12:
                        text += f"| ... | *+{len(plan.files) - 12} more files* |\n"
                    text += "\n"
                    yield _emit(text)

                # ─── Architect: show the task breakdown ───
                elif node_name == "architect" and "task_plan" in node_output and node_output["task_plan"]:
                    task_plan = node_output["task_plan"]
                    n = len(task_plan.tasks)
                    text = f"## Implementation Plan ({n} tasks)\n\n"
                    text += "| # | Type | File | Description |\n"
                    text += "|---|------|------|-------------|\n"
                    for t in task_plan.tasks[:10]:
                        icon = "cmd" if t.is_command else "code"
                        short_path = t.filepath.split("/")[-1] if "/" in t.filepath else t.filepath
                        desc = t.description[:70] + "..." if len(t.description) > 70 else t.description
                        text += f"| {t.id + 1} | `{icon}` | `{short_path}` | {desc} |\n"
                    if n > 10:
                        text += f"| ... | | | *+{n - 10} more tasks* |\n"
                    text += "\n---\n\n### Starting implementation...\n\n"
                    yield _emit(text)

                # ─── Coder Worker: show each file being created ───
                elif node_name == "coder_worker" and "completed_files" in node_output:
                    files = node_output["completed_files"]
                    for f in files:
                        if f.startswith("ERROR"):
                            yield _emit(f"> **Error:** `{f}`\n\n")
                        else:
                            short = f.split("/")[-1] if "/" in f else f
                            yield _emit(f"- Created `{short}`\n")

                # ─── Merger: all files done ───
                elif node_name == "merger":
                    yield _emit("\n---\n\n## Verifying Project\n\nAll files created. Running verification...\n\n")

                # ─── Verify-fix subgraph: show final verdict + summary ───
                elif node_name == "verify_fix":
                    v = node_output.get("verdict", "")
                    if v == "HEALTHY":
                        yield _emit(
                            "### Server Status\n\n"
                            "> **VERDICT: HEALTHY**\n>\n"
                            "> Server is running with zero errors.\n\n"
                        )
                    elif v == "ERRORS_FOUND":
                        fix_attempts = node_output.get("fix_attempts", 0)
                        yield _emit(
                            f"### Server Status (after {fix_attempts} fix attempt(s))\n\n"
                            "> **VERDICT: ERRORS FOUND** — Some errors remain, may need manual review.\n\n"
                        )
                    elif v == "NO_SERVER":
                        yield _emit("> **Note:** No dev server configured for this project type.\n\n")

                    # Show final response from finalizer
                    response = node_output.get("response", "")
                    if response:
                        yield _emit("\n---\n\n## Summary\n\n" + response + "\n\n")

                # ─── Action result (the agent's full report) ───
                elif node_name == "action_agent" and "action_result" in node_output:
                    result_text = node_output["action_result"]
                    if result_text:
                        yield _emit("\n---\n\n## Result\n\n")
                        yield _emit(result_text + "\n\n")

        yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error("stream_chat_events failed: %s", e, exc_info=True)
        error_msg = str(e)
        # Truncate very long error messages (e.g. GraphRecursionError)
        if len(error_msg) > 300:
            error_msg = error_msg[:300] + "..."
        yield _emit(
            "\n---\n\n## Error\n\n"
            f"> **The agent encountered an error:** {error_msg}\n\n"
            "The project files created so far should still be on disk. "
            "You can ask the agent to continue or fix errors.\n\n"
        )
        yield "data: [DONE]\n\n"


# ═══════════════════════════════════════════════════════════════════
# API Endpoints
# ═══════════════════════════════════════════════════════════════════

@app.post("/api/generate")
async def generate_project(request: UserPromptRequest):
    """Generate project with streaming updates."""
    return StreamingResponse(
        stream_agent_events(request.prompt, request.projectDir),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint compatible with the VSCode extension's SSE parser."""
    return StreamingResponse(
        stream_chat_events(request.message, request.projectDir, request.conversationHistory),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/pending-question")
async def get_pending_question():
    """Check if the agent is waiting for user input."""
    try:
        question = _user_question_queue.get_nowait()
        return {"question": question}
    except Exception:
        return {"question": None}


@app.post("/api/answer")
async def post_answer(request: AnswerRequest):
    """Submit user's answer to a pending ask_user question."""
    _user_answer_queue.put(request.answer)
    return {"status": "ok"}


@app.get("/health")
async def health():
    return {"status": "healthy", "message": "LangGraph Coder Agent API is running"}


@app.get("/")
async def root():
    return {
        "message": "LangGraph Coder Agent API",
        "architecture": "StateGraph with fan-out workers, verify-fix subgraph, structured outputs",
        "endpoints": {
            "POST /api/generate": "Generate a project from a prompt (structured SSE)",
            "POST /api/chat": "Chat endpoint for VSCode extension (content SSE)",
            "GET /api/pending-question": "Check for pending user questions",
            "POST /api/answer": "Submit answer to pending question",
            "GET /health": "Health check",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info", timeout_keep_alive=600)
