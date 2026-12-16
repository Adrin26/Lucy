"""Calculator tool. LLMs are bad at arithmetic, so they should call this instead.

Never use Python's eval() on model output: the model could send code. This parses
the expression with `ast` and only allows numbers and maths operators.
"""

import ast
import math
import operator

from langchain_core.tools import tool

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs}
_MAX_POWER = 1000


def _eval(node: ast.AST) -> float:
    match node:
        case ast.Constant(value=int() | float() as v):
            return v
        case ast.BinOp(left, op, right) if type(op) in _OPS:
            a, b = _eval(left), _eval(right)
            if isinstance(op, ast.Pow) and abs(b) > _MAX_POWER:
                raise ValueError("exponent too large")
            return _OPS[type(op)](a, b)
        case ast.UnaryOp(op, operand) if type(op) in _OPS:
            return _OPS[type(op)](_eval(operand))
        case ast.Call(func=ast.Name(id=name), args=args) if name in _FUNCS:
            return _FUNCS[name](*(_eval(a) for a in args))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")


def evaluate(expression: str) -> float:
    return _eval(ast.parse(expression.replace("^", "**"), mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Evaluate a maths expression exactly. Use this for ANY arithmetic.

    Supports + - * / // % ** and sqrt(), round(), abs(). Example: "(120 * 0.15) + 8".
    """
    try:
        result = evaluate(expression)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
        return f"Error: could not calculate '{expression}': {e}"
    return str(round(result, 10)) if isinstance(result, float) else str(result)
