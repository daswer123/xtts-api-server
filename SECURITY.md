# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `xtts-api-server`, please **do not** open a public GitHub issue with exploit details.

Instead, report it privately via:

1. **GitHub Private Vulnerability Reporting** (Security tab -> *Report a vulnerability*), if enabled on the repository.
2. **Email:** `daswerq123@gmail.com` with `[SECURITY] xtts-api-server` in the subject line.

Please include a clear description of the issue, reproduction steps, and affected version.

## Deployment Note

`xtts-api-server` is designed for local or trusted private network use (for example alongside SillyTavern or OpenWebUI). If you expose it beyond `localhost`, place it behind an authenticated reverse proxy.
