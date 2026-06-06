#!/usr/bin/env bash
# Persist GitHub SSH key on Matpool network disk (/mnt) and link into ~/.ssh.
#
# One-time:
#   bash scripts/setup_git_ssh.sh
#   cat /mnt/ssh/id_ed25519.pub   # add to GitHub → Settings → SSH keys
#   ssh -T git@github.com
#
# After instance restore:
#   source scripts/env.sh         # auto-relinks key from /mnt/ssh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_STORE="${GIT_SSH_STORE:-/mnt/ssh}"
KEY_NAME="${GIT_SSH_KEY_NAME:-id_ed25519}"
PRIV="${SSH_STORE}/${KEY_NAME}"
PUB="${PRIV}.pub"
GITHUB_HOST="${GIT_SSH_HOST:-github.com}"
GIT_REMOTE_SSH="${GIT_REMOTE_SSH:-git@github.com:SamhandsomeLee/NanoGPT.git}"

mkdir -p "$SSH_STORE"
chmod 700 "$SSH_STORE"

if [[ ! -f "$PRIV" ]]; then
  echo "generating new key: $PRIV"
  ssh-keygen -t ed25519 -C "nanogpt-git@$(hostname)" -f "$PRIV" -N ""
else
  echo "reuse existing key: $PRIV"
fi
chmod 600 "$PRIV"
chmod 644 "$PUB"

mkdir -p ~/.ssh
chmod 700 ~/.ssh
ln -sf "$PRIV" ~/.ssh/"$KEY_NAME"
ln -sf "$PUB" ~/.ssh/"$KEY_NAME.pub"

if ! grep -q "$GITHUB_HOST" ~/.ssh/known_hosts 2>/dev/null; then
  ssh-keyscan -t ed25519 "$GITHUB_HOST" >> ~/.ssh/known_hosts 2>/dev/null || true
  chmod 644 ~/.ssh/known_hosts
fi

if [[ -d "$ROOT/.git" ]]; then
  current="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
  if [[ "$current" != "$GIT_REMOTE_SSH" ]]; then
    git -C "$ROOT" remote set-url origin "$GIT_REMOTE_SSH"
    echo "git remote origin -> $GIT_REMOTE_SSH"
  else
    echo "git remote origin already SSH"
  fi
fi

echo ""
echo "=== public key (add to GitHub if not yet) ==="
cat "$PUB"
echo "============================================"
echo "store: $SSH_STORE"
echo "test:  ssh -T git@$GITHUB_HOST"
