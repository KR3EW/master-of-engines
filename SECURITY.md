# Security

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private reporting instead:
**[Report a vulnerability](https://github.com/KR3EW/master-of-engines/security/advisories/new)**.

You can expect a first answer within a few days. Once a fix is released, the report is credited unless you prefer
otherwise.

## Scope

MoE runs a local HTTP server and loads model files from disk. Reports about the server (request handling, memory
safety, path handling), the model loaders (malformed checkpoint files) and the benchmark submission pipeline are in
scope.

## Leaked credentials

If you find a credential or private data anywhere in this repository or its history, report it the same way.
