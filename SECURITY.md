# Security Policy

## Supported Versions

MIB is in active development (alpha). Only the latest minor release on `main` receives security updates.

| Version | Supported |
|---------|-----------|
| latest `main` | ✅ |
| older tags    | ❌ |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security-sensitive reports.

Instead, use one of these channels:

- **GitHub Security Advisories** — open a private advisory at
  <https://github.com/michelesanfilippo/MIB-Man-In-Black/security/advisories/new>
- **Email** — open a private repository issue marked `security:` if you cannot use advisories.

We aim to acknowledge new reports within **5 working days** and to provide an
initial assessment (severity, impact, planned remediation) within **15 working
days**.

## What is in scope

- Code execution issues in the `mib` CLI, hooks, or MCP server.
- Data exposure through the redaction filter (`mib/utils/redact.py`) — false
  negatives on common secret patterns.
- Memory store corruption that could leak data across users on a shared host.
- Supply-chain integrity (CI workflows, GitHub Actions).

## What is out of scope

- Vulnerabilities in third-party LLM providers (Anthropic, AWS Bedrock, Ollama)
  — report to the provider.
- DoS by feeding very large transcripts — MIB is a local tool, not a server.
- Lack of encryption at rest — the DNA store lives under the user's home
  directory and inherits OS-level permissions. Encryption-at-rest is a planned
  feature, not a security guarantee today.
