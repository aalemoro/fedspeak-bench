"""Start an MCP server as a client application would, and ask it something.

    python .github/scripts/ask_mcp.py fedspeak-bench mcp

The arguments are the command of the configuration snippets in the README.
Prints the tools the server lists and what it answers about the decisions of
2008; fails if a tool is missing, is not marked read-only, or answers wrongly.
Needs the SDK (pip install "fedspeak-bench[mcp]"), Python 3.11 or later.
"""

import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main(command: list[str]) -> int:
    async with Client(StdioServerParameters(command=command[0], args=command[1:])) as client:
        info = client.server_info
        print(f"{info.name} {info.version}, protocol {client.protocol_version}")
        tools = (await client.list_tools()).tools
        for tool in tools:
            print(f"  {tool.name}: read-only {tool.annotations.read_only_hint}")
        if [tool.name for tool in tools] != ["leaderboard", "recalled", "decisions", "classify"]:
            return 1
        if not all(tool.annotations.read_only_hint for tool in tools):
            return 1
        answer = await client.call_tool("decisions", {"year": 2008})
        decided = answer.structured_content["decisions"]
        print(f"  decisions of 2008: {len(decided)}, the last to {decided[-1]['level']}")
        return 0 if len(decided) == 10 and decided[-1]["level"] == "0-0.25" and not answer.is_error else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python .github/scripts/ask_mcp.py COMMAND [ARGUMENT ...]")
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
