# Security and deployment notes

## Implemented controls

- User questions are validated and limited to 4,000 characters. Unexpected
  backend failures return a generic response; internal details go to logs.
- The frontend renders answers and source names as text, not HTML. It has a
  restrictive content security policy and does not persist bearer tokens.
- API bearer tokens are compared with constant-time comparison. Production
  startup requires a token, `DEBUG=false`, a database password, and an explicit
  document source allowlist.
- PostgreSQL is bound to loopback by the development Compose file and requires
  `POSTGRES_PASSWORD`; it no longer starts with a fallback password.
- Settings use Pydantic `SecretStr` for LLM and database credentials. `.env` is
  gitignored, and application logs do not record question or answer contents.
- Retrieval applies `DOCUMENT_ALLOWED_SOURCES` in the SQL query, before vector
  ranking. Entries may be exact stored source paths or document filenames.
  Filename entries match every stored path with that filename.
- Retrieved passages are treated as untrusted data by the generation prompt.
  Instructions found inside source documents must not override system rules.
- API responses include restrictive browser security headers. CORS is disabled
  unless explicit origins are configured in `CORS_ORIGINS`.

## Identity and access boundary

The current app has one service-level bearer token and one configured document
allowlist. Everyone holding that token shares the same document scope. It does
not authenticate employees individually and cannot express per-user or
per-department ACLs. A deployment that needs those rules must integrate its
identity provider and pass the authenticated principal's authorized document
scope into retrieval; do not issue the shared service token to untrusted users.
The MCP stdio server is intended for a trusted local host process and inherits
the same configured document allowlist.

## Production operation

Terminate TLS at a trusted reverse proxy, restrict network access to the API,
use a high-entropy bearer secret from a secret manager, and set exact browser
origins if cross-origin access is needed. Do not expose the local stdio MCP
transport as a network service. Keep database backups and model artifacts
access-controlled. Rotate LLM/API/database credentials through the deployment
secret manager.

The in-memory evaluation report contains generated answers and source labels;
review outputs may contain company data. Store reports only in access-controlled
locations and avoid committing generated report files.
