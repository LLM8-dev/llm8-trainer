# Security Policy

## Reporting a vulnerability

Report vulnerabilities privately to the maintainers. Do not open a
public issue for a suspected vulnerability.

## Posture

- **No network surface**: training and generation are local processes that
  read local files and emit local files.
- **Local artifacts stay local**: corpora, checkpoints, and generated
  outputs are untracked build artifacts.
- **Scratch work only under the system temp directory**: `--check` compiles
  generated code in `/tmp`, never inside the repository.
- **No credentials**: nothing here stores, forwards, or prints secrets.
