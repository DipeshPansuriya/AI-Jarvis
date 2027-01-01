# Security policy

## Reporting a vulnerability
Please report privately: open the **Security** tab of this repository and choose **Report a
vulnerability** (GitHub private vulnerability reporting). Do not open a public issue for a
security problem.

Include what you did, what happened, what you expected, and the commit you used. This is a
single-maintainer project: reports are handled on a best-effort basis.

## Supported versions
Only the latest commit on `main`.

## What the project does today
- Secrets are read from a local `.env` file that git ignores.
- Tool calls, outbound network use and log redaction have their own modules and tests under
  `src/jarvis` and `tests`.
- The phone server is off by default and listens on this Mac only. Do not set `phone.allow_lan: true`:
  without a CA certificate, another device on the same Wi-Fi may be able to relay the connection.

This is an assistant that can act on your Mac. Review its configuration before you enable tools.
