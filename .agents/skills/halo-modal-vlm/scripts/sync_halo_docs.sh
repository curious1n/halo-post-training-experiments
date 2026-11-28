#!/usr/bin/env bash
set -euo pipefail

# Sync White Circle Halo agent-docs, skills, and example configs into the
# gitignored local references directory for the halo-modal-vlm skill.
#
# Usage:
#   ./sync_halo_docs.sh              # sync pinned commit (or main if unset)
#   HALO_REF=main ./sync_halo_docs.sh # sync latest main

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST_DIR="${SKILL_DIR}/references/upstream"

REPO_URL="${HALO_REPO_URL:-https://github.com/whitecircle/halo.git}"
HALO_REF="${HALO_REF:-707d050064e9a42b9c354d802936832968140edf}"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "Syncing whitecircle/halo (${HALO_REF}) -> ${DEST_DIR}"

git clone --filter=blob:none --no-checkout --depth 1 "${REPO_URL}" "${TMP_DIR}/halo"
git -C "${TMP_DIR}/halo" sparse-checkout init --cone
git -C "${TMP_DIR}/halo" sparse-checkout set \
  agent-docs \
  skills \
  examples

if [[ "${HALO_REF}" != "main" ]]; then
  git -C "${TMP_DIR}/halo" fetch --depth 1 origin "${HALO_REF}"
  git -C "${TMP_DIR}/halo" checkout FETCH_HEAD
else
  git -C "${TMP_DIR}/halo" checkout main
fi

RESOLVED_SHA="$(git -C "${TMP_DIR}/halo" rev-parse HEAD)"

rm -rf "${DEST_DIR}"
mkdir -p "${DEST_DIR}"

for item in agent-docs skills examples LICENSE README.md; do
  if [[ -e "${TMP_DIR}/halo/${item}" ]]; then
    cp -R "${TMP_DIR}/halo/${item}" "${DEST_DIR}/${item}"
  fi
done

cat > "${DEST_DIR}/SYNC_INFO.txt" <<EOF
repo: ${REPO_URL}
requested_ref: ${HALO_REF}
resolved_sha: ${RESOLVED_SHA}
synced_at_utc: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
EOF

echo "Synced whitecircle/halo @ ${RESOLVED_SHA} into ${DEST_DIR}"
