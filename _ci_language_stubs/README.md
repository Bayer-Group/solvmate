# CI Language Stubs

This directory contains minimal, self-contained placeholder files (`test.c` and `test.py`) with no external dependencies.

## Why This Folder Exists

Solvmate 3.0 is implemented entirely in Rust and static WebAssembly/JavaScript, and no longer ships Python or C code in production. However, organization-level GitHub Actions / code-scanning workflows expect at least one `.py` and one `.c` source file to be present in the repository and fail if none are found.

Keeping these minimal "Hello, world!" stubs here satisfies those CI checks cleanly without introducing any Python or C dependencies into the project. For the Python analysis and plotting scripts used in the preprint, please see the [`v3.0-preprint-arxiv`](https://github.com/jmwoll/solvmate/releases/tag/v3.0-preprint-arxiv) release.
