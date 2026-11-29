# ADR 002 — Use of SQLite with SQLAlchemy for the MVP Prototype

- **Status:** Accepted
- **Date:** 2026-11-18
- **Deciders:** Dev A, Dev B

## Context and Problem Statement
The original PFA specification mentions PostgreSQL. However, setting up, configuring, and managing a separate PostgreSQL server for a single-classroom local prototype introduces unnecessary deployment friction, operational overhead, and potential failure points during live demonstrations on a laptop.

## Decision Outcome
**Selected: SQLite with WAL (Write-Ahead Logging) via SQLAlchemy 2.0 ORM.**
- Data is stored in a single local file (`data/nimo.db`).
- All persistence logic is encapsulated behind domain repositories (`ContentBlockRepository`, `SessionRepository`).
- Switching to PostgreSQL in the future requires only changing the `DATABASE_URL` connection string in `.env` without modifying a single line of business logic.

## Consequences
- Positive: Zero installation required, zero external service dependencies, instantaneous demo startup, and file-based backups.
- Negative: Single-writer concurrency (completely acceptable since NIMO is a single-classroom application with one active session).
