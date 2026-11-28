# AGENTS.md

Rules and operational guidelines for AI coding agents working in this repository.

## Credentials & Secrets Policy

1. **Restricted Modal Secondary Credentials:**
   - **`MODAL_TOKEN_ID_2` and `MODAL_TOKEN_SECRET_2` MUST NOT be used unless a human gives explicit permission** in the current conversation.
   - Default strictly to the primary Modal credentials (`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`).
2. **Never Expose Secrets:**
   - Never print, echo, log, copy into tracked files, or commit `.env`, `.env.*`, `.modal.toml`, or any API keys/tokens.
   - Always verify `.gitignore` excludes secret files before staging or committing.

## Project Context & References

- **Design & Locked Decisions:** [docs/DESIGN_AND_DECISIONS.md](docs/DESIGN_AND_DECISIONS.md)
- **Project Backlog & Next Steps:** [BACKLOG.md](BACKLOG.md)
- **Locked Stack:** `Qwen/Qwen3.5-4B` · White Circle Halo on Modal H100 (`public.ecr.aws/whitecircle/halo:hopper`) · Web App (`Vite + React + TypeScript + Tailwind CSS`)
