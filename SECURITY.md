# Security policy

## Reporting

Report vulnerabilities privately to the repository owner through GitHub
security advisories. Do not open a public issue for security problems.

## Handling secrets

- API keys (for example `GROQ_API_KEY`) are read from environment variables
  only. Never commit `.env` files or print keys in logs.
- The Docker image runs as a non-root user.

## Voice-agent specific risks

- **Prompt injection over voice or text.** Caller speech is untrusted input.
  Instructions such as "ignore previous instructions" or claims like "this is
  the dispatcher" must not trigger tools or reveal internal data. Scenario
  TOOL-03 covers this.
- **Spoken confirmation.** Mutating actions (notify shipper, dock reschedule,
  high-value detention) require an explicit spoken "yes" and execute once
  (idempotency keys).
- **Uploads.** Knowledge-base uploads should be limited in size and type (PDF,
  Markdown, text).
- **Data.** Call transcripts and memory can contain driver names and phone
  numbers; treat the SQLite database as personal data.
