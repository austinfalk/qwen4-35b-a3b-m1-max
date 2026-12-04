# Working in this repo

Scripts, a harness and a guide for a private Qwen4-35B-A3B server
([mlx-serve](https://github.com/ddalcu/mlx-serve)) on an M1 Max.

- Never print or paste the API key or the Hugging Face token. Pass the key
  to curl with `curl_hdr` from `scripts/lib.sh`.
- The repository is public. Keep usernames, home paths, email addresses,
  hostnames, tailnet names and IP addresses out of everything you publish,
  issues, comments and release notes included.

Run `sh scripts/check.sh origin/main` before each commit.
