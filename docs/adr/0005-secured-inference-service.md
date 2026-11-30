# ADR 0005: Secured inference service and dashboard

- **Status:** Accepted
- **Date:** 2026-11-29

## Context
Milestone 1 commits to a secured inference service and dashboard (FastAPI, Streamlit, Docker Compose) with security by design.

## Decision
- FastAPI service with hashed API keys and three roles (viewer, operator, admin); see `docs/api_inventory.md`.
- Streamlit dashboard that holds no privileges itself: every action uses the logged-in user's key; idle session expiry (15 min); logout clears session state and the data cache.
- The serving path re-uses the training preprocessing functions (no training/serving skew); the first 10 minutes of a submitted window are the reference (normal) period.
- Docker Compose: non-root, read-only containers bound to localhost; keys provided as a Docker secret.

## Alternatives considered
- OAuth2/OIDC login: stronger, but needs an identity provider; out of scope for a capstone running locally. API keys with RBAC demonstrate the access-control design.
- JWT sessions in the dashboard: unnecessary because the API key never leaves the server-side Streamlit session.

## Consequences
- Single-process rate limiting (documented limitation).
- No TLS on localhost; required before any network deployment.
