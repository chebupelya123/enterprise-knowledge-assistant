# MCP server

The MCP server exposes the existing RAG service over the local `stdio`
transport. It creates the database, embedding, reranker, and LLM clients only
when a tool is first called.

## Start

From the repository root, install the project and start the server:

```powershell
python -m pip install -e .
python -m knowledge_assistant.mcp_server
```

The server waits for an MCP host on stdin/stdout. Keep stdout reserved for the
protocol; diagnostics are written through Python logging to stderr.

## Tools

- `ask_assistant(question)` runs the existing LangGraph-backed RAG service and
  returns the answer, model name, and authoritative source list.
- `search_documents(query, top_k=5)` embeds the query, searches the vector
  store, reranks the results, and returns source, chunk index, score, and text.
  `top_k` must be between 1 and 20.

## MCP host configuration

Use the absolute Python executable and repository path for the host's stdio
server entry. For example, in an MCP client JSON configuration:

```json
{
  "mcpServers": {
    "enterprise-knowledge-assistant": {
      "command": "D:\\enterprise-knowledge-assistant\\.venv\\Scripts\\python.exe",
      "args": ["-m", "knowledge_assistant.mcp_server"],
      "cwd": "D:\\enterprise-knowledge-assistant"
    }
  }
}
```

The server uses the project's normal `.env` settings for database and model
credentials. The MCP SDK also supports Streamable HTTP for deployment, but this
project currently starts the local stdio transport.
