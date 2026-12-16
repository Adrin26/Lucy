"""Phase 1: LCEL chains.

LCEL (LangChain Expression Language) joins Runnables with `|`:

    prompt | model | parser

Each part is a Runnable: it has .invoke() (one input), .stream() (chunks as they
arrive) and .batch() (many inputs). The output of one part is the input of the next.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from lucy.prompts import load_prompt
from lucy.schemas import Summary, TodoList


def _system(name: str) -> tuple[str, str]:
    # Prompt files are plain text. Escape braces so the template engine
    # does not read them as {variables}.
    text = load_prompt(name).replace("{", "{{").replace("}", "}}")
    return ("system", text)


def build_chat_chain(model: BaseChatModel) -> Runnable:
    """Input: {"history": [messages], "input": str}  ->  Output: str"""
    prompt = ChatPromptTemplate.from_messages(
        [
            _system("system"),
            MessagesPlaceholder("history", optional=True),
            ("human", "{input}"),
        ]
    )
    return prompt | model | StrOutputParser()


def build_summarize_chain(model: BaseChatModel) -> Runnable:
    """Input: {"text": str}  ->  Output: Summary"""
    prompt = ChatPromptTemplate.from_messages(
        [_system("summarize"), ("human", "Summarise this text:\n\n{text}")]
    )
    return prompt | model.with_structured_output(Summary)


def build_todo_chain(model: BaseChatModel) -> Runnable:
    """Input: {"text": str}  ->  Output: TodoList"""
    prompt = ChatPromptTemplate.from_messages(
        [_system("todo"), ("human", "Make a to-do list from these notes:\n\n{text}")]
    )
    return prompt | model.with_structured_output(TodoList)
