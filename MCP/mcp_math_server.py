"""MCP math server. Run directly with `python mcp_math_server.py`."""

from mcp.server.fastmcp import FastMCP
import math
import sys

# Expose the math functions as MCP tools.
mcp = FastMCP("Math")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together. Use for addition operations."""
    return a + b

@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together. Use for multiplication operations."""
    print(f"[math-server] multiply(a={a}, b={b})", file=sys.stderr)
    return a * b

@mcp.tool()
def divide(a: float, b: float) -> str:
    """Divide the first number by the second. Returns error if dividing by zero."""
    if b == 0:
        return "Error: Cannot divide by zero"
    print(f"[math-server] divide(a={a}, b={b})", file=sys.stderr)
    return str(a / b)

@mcp.tool()
def square_root(number: float) -> str:
    """Calculate the square root of a number."""
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


if __name__ == "__main__":
    # Use stdio so the agent can communicate with this subprocess.
    mcp.run(transport="stdio")