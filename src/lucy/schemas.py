"""Pydantic schemas for structured output.

The model is asked to return JSON that matches these classes. Field descriptions
are sent to the model as part of the JSON schema, so write them as instructions.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Summary(BaseModel):
    title: str = Field(description="A short title for the text, max 8 words.")
    summary: str = Field(description="The main idea in 1-3 sentences.")
    key_points: list[str] = Field(description="3-5 key points, one short sentence each.")


class Task(BaseModel):
    title: str = Field(description="The action to do, starting with a verb.")
    priority: Literal["low", "medium", "high"] = Field(description="How urgent or important.")
    due: str | None = Field(
        default=None, description="When it is due, as written in the text. null if not given."
    )


class TodoList(BaseModel):
    tasks: list[Task] = Field(description="Every action the text asks for, in order.")
