"""Lucy's tools. Each tool is a function with a name, a docstring and typed
arguments; LangChain turns that into the JSON schema the model sees.

The docstring IS the tool's instruction to the model: say when to use it.
"""

from lucy.tools.calculator import calculator
from lucy.tools.clock import get_current_datetime
from lucy.tools.search import web_search
from lucy.tools.weather import get_weather_forecast

ALL_TOOLS = [calculator, get_current_datetime, get_weather_forecast, web_search]

__all__ = ["ALL_TOOLS", "calculator", "get_current_datetime", "get_weather_forecast", "web_search"]
