"""Read-only task tool for the general worker. Changes go through the approval path."""

from langchain_core.tools import BaseTool, tool

from lucy.tasks.store import TaskStore, format_tasks


def make_task_tools(store: TaskStore) -> list[BaseTool]:
    @tool
    def list_tasks(include_done: bool = False) -> str:
        """Show the user's task list (id, title, due date, reminder). Read-only: to add,
        complete, change or delete tasks, the request goes through approval instead."""
        return format_tasks(store.list_tasks(include_done))

    return [list_tasks]
