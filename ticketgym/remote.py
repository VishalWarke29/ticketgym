"""Play tickets through the MCP server, over a real client connection to a separate process."""
import asyncio, json, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from .world import READS
async def _play(agent, numbers, split):
    out = []; ms = []
    async with stdio_client(StdioServerParameters(command=sys.executable, args=['-m', 'ticketgym.server'])) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize(); tools = [t.name for t in (await s.list_tools()).tools]
            async def call(name, **a): t = time.perf_counter(); x = (await s.call_tool(name, a)).content[0].text; ms.append((time.perf_counter() - t) * 1000); return x
            for n in numbers:
                text = await call('start_ticket', number=n, split=split); seen = {}; trace = []; done = False
                while not done:
                    t = agent(text, seen, trace); o = json.loads(await call(t)); done = o.pop('ticket_finished'); trace.append(t)
                    if t in READS: seen[t] = o
                out.append((trace, json.loads(await call('ticket_result'))))
    return tools, out, sorted(ms)
def play(agent, numbers, split='unseen'): return asyncio.run(_play(agent, numbers, split))
