"""
Schemas for the LangGraph Coder Agent.
Clean TypedDict state + Pydantic structured output models.
Follows the same pattern as the blog-writer agent.
"""

from __future__ import annotations

import operator
from typing import TypedDict, Optional, Literal, Annotated, List

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════
# 1) Structured Output Models (used with llm.with_structured_output)
# ═══════════════════════════════════════════════════════════════════

class RouterDecision(BaseModel):
    """Router decides: generate a new project or act on existing one."""
    intent: Literal["generate", "action"] = Field(
        description="'generate' = create new project from scratch. 'action' = run/fix/modify existing project."
    )
    reasoning: str = Field(description="Brief explanation of why this intent was chosen")


class FileSpec(BaseModel):
    """A file in the planned project."""
    path: str = Field(description="Absolute path to the file")
    purpose: str = Field(description="What this file does — e.g. 'Header component with nav links and mobile menu'")


class Plan(BaseModel):
    """Complete project plan created by the Planner."""
    name: str = Field(description="Project name in kebab-case, e.g. 'my-blog-app'")
    description: str = Field(description="One-line description of what the project does")
    techstack: str = Field(description="Tech stack, e.g. 'Next.js 14 + TypeScript + Tailwind CSS'")
    project_root: str = Field(description="Absolute path to the project root directory, e.g. '/Users/user/Desktop/my-blog-app'")
    features: List[str] = Field(description="List of features the project will have")
    files: List[FileSpec] = Field(description="Complete list of files to create, each with path and purpose")


class ImplementationTask(BaseModel):
    """A single implementation task for the coder."""
    id: int = Field(description="Task order (1-based)")
    filepath: str = Field(description="Absolute path to the file or directory for this task")
    description: str = Field(
        description="Detailed description of what to implement — specific enough for a coder to execute without ambiguity"
    )
    is_command: bool = Field(
        default=False,
        description="True if this task is a shell command (scaffold, install deps) rather than writing a file"
    )
    depends_on: List[int] = Field(
        default_factory=list,
        description="IDs of tasks that must be completed before this one. Empty = can run in parallel."
    )


class TaskPlan(BaseModel):
    """Ordered list of implementation tasks from the Architect."""
    tasks: List[ImplementationTask] = Field(
        description="Ordered list of implementation tasks. Scaffold first, then configs, then core code, then UI."
    )


class ErrorAnalysis(BaseModel):
    """Structured analysis of errors found in server log or build output."""
    has_errors: bool = Field(description="True if actual errors were found (not warnings or false positives)")
    errors: List[str] = Field(default_factory=list, description="List of distinct error messages found")
    root_cause: str = Field(default="", description="Best guess at the root cause")
    fix_suggestion: str = Field(default="", description="Suggested fix approach")
    files_to_check: List[str] = Field(default_factory=list, description="Files likely causing the errors")


class ActionAnalysis(BaseModel):
    """Structured analysis of what an action request requires."""
    action_type: Literal["run", "fix", "modify", "deploy", "test", "refactor", "info", "other"] = Field(
        description="Type of action the user is requesting"
    )
    summary: str = Field(description="One-line summary of what needs to be done")
    affected_files: List[str] = Field(
        default_factory=list,
        description="Files that likely need to be read or modified"
    )
    steps: List[str] = Field(
        description="Ordered list of concrete steps to complete this action"
    )


# ═══════════════════════════════════════════════════════════════════
# 2) Graph State (TypedDict with annotated reducers)
# ═══════════════════════════════════════════════════════════════════

class ProjectState(TypedDict, total=False):
    """Main state flowing through the LangGraph.
    Uses operator.add for list fields that accumulate across nodes."""

    # ─── Input (set once at invocation) ───
    user_prompt: str
    project_dir: Optional[str]
    conversation_history: list  # [{role, content}, ...]
    system_info: dict

    # ─── Router output ───
    intent: str  # "generate" or "action"
    existing_files: str  # file listing of project dir

    # ─── Generate path: Planner → Architect → Coder ───
    plan: Optional[Plan]
    task_plan: Optional[TaskPlan]
    current_task_idx: int
    completed_files: Annotated[List[str], operator.add]  # files created so far

    # ─── Action path ───
    action_analysis: Optional[ActionAnalysis]
    action_result: str

    # ─── Verification (shared between generate + action) ───
    server_log: str
    verdict: str  # "HEALTHY", "ERRORS_FOUND", "NO_LOG"
    error_analysis: Optional[ErrorAnalysis]
    fix_attempts: int

    # ─── Project memory (replaces global mutable state) ───
    last_generated_project: dict  # {"dir": ..., "name": ..., "techstack": ...}

    # ─── Output / tracking ───
    status: str  # "DONE", "IN_PROGRESS", etc.
    current_stage: str  # "routing", "planning", "coding", "verifying", etc.
    current_file: str
    progress: str  # "3/10"
    response: str  # final response text


# ═══════════════════════════════════════════════════════════════════
# 3) Worker payload (for Send() fan-out)
# ═══════════════════════════════════════════════════════════════════

class CoderWorkerPayload(TypedDict):
    """Payload sent to each coder worker via Send()."""
    task: dict  # ImplementationTask.model_dump()
    plan: dict  # Plan.model_dump()
    project_dir: str
    system_info: dict
