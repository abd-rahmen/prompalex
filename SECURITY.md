# Security Policy

## Reporting a Vulnerability

Do **not** open a public GitHub issue for suspected security vulnerabilities or exposed credentials. Instead, contact the repository maintainers privately or submit a private GitHub Security Advisory with reproduction steps and affected file paths.

## Code Mode Sandbox Notice

Code Mode runs LLM-generated Python only inside a Docker container. The host requires both the Docker CLI and a running daemon; Code Mode is disabled otherwise. The container uses a numeric non-root UID, drops all Linux capabilities, enables `no-new-privileges`, limits memory/CPU/PIDs, disables networking, uses a read-only root filesystem and work mount, and has bounded tmpfs, timeout, and output capture. Named containers are force-removed after execution, including timeout and failure paths. Test cases are sent to the harness over standard input rather than written beside candidate code.

- **Docker reduces, but does not eliminate, risk**: Keep Docker patched, use an appropriately isolated host, and do not treat containerization as a complete security boundary.
- **Untrusted inputs**: Code Mode requires Docker and cannot fall back to host subprocess execution.

## API Key Handling

- Store `GROQ_API_KEY` and `GEMINI_API_KEY` exclusively in `.env` (covered by `.gitignore`).
- Never log, print, or export API keys into bundles. Docker receives no explicit host environment-variable forwarding.
- Prompts matching supported Google, Groq, OpenAI-style, AWS, or GitHub credential patterns are rejected before pipeline execution. History also scans serialized result text before save/import; this pattern-based guard is defense in depth, not a complete secret detector.
- Analyzer, Architect, and judge inputs are serialized as JSON data with explicit instructions not to follow embedded commands. This reduces delimiter injection risk but does not replace provider-side safeguards or human review.
