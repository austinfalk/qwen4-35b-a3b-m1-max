# Security policy

This is a personal setup guide, maintained by one person. There is no
response-time promise, and nothing here is a supported product.

## Reporting a vulnerability

Report it privately on this repository's **Security** tab, with
**Report a vulnerability**. Do not open a public issue for a vulnerability.

## In scope

- The scripts in `scripts/`, and the bench harness this repo runs from its
  `deep-mountain` submodule, which passes the API key to the candidate server.
- The docs' instructions about the API key or the Hugging Face token, for
  example a step that would expose either.

## Out of scope

Report these to their own projects:

- mlx-serve: [ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve).
- The model's behavior or output: report it to whoever published the model
  or the adapter.
