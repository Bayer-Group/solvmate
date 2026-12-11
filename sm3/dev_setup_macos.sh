#!/usr/bin/env bash
set -euo pipefail

# Solvmate 3.0 macOS developer setup & zero-dependency offline build check.
# Safe to re-run (skips rustup installation if already present).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Load existing Cargo environment if present, otherwise install rustup.
if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi

if ! command -v rustup >/dev/null 2>&1; then
    echo "Installing rustup..."
    # Alternative via Homebrew: brew install rustup && rustup-init -y
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
else
    echo "rustup already installed: $(rustup --version)"
fi

# 2. Ensure the bare browser WebAssembly target is installed.
echo "Adding wasm32-unknown-unknown target..."
rustup target add wasm32-unknown-unknown

# 3. Verify zero-dependency offline build, tests, and WASM output.
cd "$SCRIPT_DIR"

echo "Running offline workspace tests..."
cargo test-all

echo "Building zero-dependency WASM module..."
cargo wasm

cp target/wasm32-unknown-unknown/wasm-release/solvmate_web.wasm web/solvmate_web.wasm

echo ""
echo "Setup complete!"
echo "  rustc: $(rustc --version)"
echo "  wasm:  $(ls -lh web/solvmate_web.wasm | awk '{print $5, $9}')"
echo ""
echo "Preview locally with:"
echo "  python3 -m http.server 8080 --directory \"$SCRIPT_DIR/web\""
