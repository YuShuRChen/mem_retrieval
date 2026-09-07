#!/usr/bin/env bash

# Shared Git lifecycle for the persistent Hugging Face dataset checkout.

DATA_REPO_ROOT="${DATA_REPO_ROOT:-/state/four_pass_ingestion-v6}"
DATA_REPO_URL="${DATA_REPO_URL:-https://huggingface.co/datasets/${HF_DATASET_REPO:-TGMR/four_pass_ingestion}}"
DATA_REPO_BRANCH="${DATA_REPO_BRANCH:-main}"
DATA_REPO_LOCK_FILE="${DATA_REPO_LOCK_FILE:-/state/.four-pass-ingestion-git.lock}"
DATA_REPO_MIGRATION_MARKER="${DATA_REPO_MIGRATION_MARKER:-/state/.four-pass-ingestion-git-migrated}"
LEGACY_UPLOAD_ROOTS="${LEGACY_UPLOAD_ROOTS:-/state/hf-upload /state/hf-upload-qwen3-small /state/hf-upload-gpt-oss}"
MIGRATE_LEGACY_UPLOAD_ROOTS="${MIGRATE_LEGACY_UPLOAD_ROOTS:-true}"
DATA_REPO_GIT_NAME="${DATA_REPO_GIT_NAME:-Nautilus ingestion}"
DATA_REPO_GIT_EMAIL="${DATA_REPO_GIT_EMAIL:-noreply@nrp-nautilus.io}"
DATA_REPO_INSTALL_LFS="${DATA_REPO_INSTALL_LFS:-true}"

repository_log() {
  if declare -F log >/dev/null 2>&1; then
    log "$*"
  else
    printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
  fi
}

git_with_hf_auth() {
  local credential_helper
  credential_helper='!f() { if [ "$1" = get ]; then echo "username=__token__"; echo "password=$HF_TOKEN"; fi; }; f'
  git \
    -c credential.helper= \
    -c "credential.helper=${credential_helper}" \
    "$@"
}

validate_repository_checkout() {
  if [ ! -d "${DATA_REPO_ROOT}/.git" ]; then
    repository_log "[GIT ERROR] ${DATA_REPO_ROOT} is not a Git repository."
    return 1
  fi

  local remote_url
  remote_url="$(git -C "${DATA_REPO_ROOT}" remote get-url origin 2>/dev/null)" || {
    repository_log "[GIT ERROR] The dataset checkout has no origin remote."
    return 1
  }
  if [ "${remote_url%/}" != "${DATA_REPO_URL%/}" ]; then
    repository_log "[GIT ERROR] Unexpected dataset origin: ${remote_url}"
    return 1
  fi

  git -C "${DATA_REPO_ROOT}" config user.name "${DATA_REPO_GIT_NAME}" || return 1
  git -C "${DATA_REPO_ROOT}" config user.email "${DATA_REPO_GIT_EMAIL}" || return 1
  if [ "${DATA_REPO_INSTALL_LFS}" = "true" ]; then
    git -C "${DATA_REPO_ROOT}" lfs install --local >/dev/null || return 1
  fi
}

clone_repository_checkout() {
  local parent_dir
  local clone_temp
  parent_dir="$(dirname "${DATA_REPO_ROOT}")"
  mkdir -p "${parent_dir}" || return 1

  if [ -e "${DATA_REPO_ROOT}" ]; then
    repository_log "[GIT ERROR] ${DATA_REPO_ROOT} exists without a .git directory; refusing to overwrite it."
    return 1
  fi

  clone_temp="$(mktemp -d "${parent_dir}/.four-pass-ingestion-clone.XXXXXX")" || return 1
  repository_log "[GIT] Cloning ${DATA_REPO_URL} into the persistent checkout."
  if ! git_with_hf_auth clone \
    --branch "${DATA_REPO_BRANCH}" \
    --single-branch \
    "${DATA_REPO_URL}" \
    "${clone_temp}/repository"; then
    repository_log "[GIT ERROR] Dataset repository clone failed; temporary files remain at ${clone_temp}."
    return 1
  fi
  if ! mv "${clone_temp}/repository" "${DATA_REPO_ROOT}"; then
    repository_log "[GIT ERROR] Could not install the cloned dataset checkout."
    return 1
  fi
  rmdir "${clone_temp}" || true
}

refresh_repository_checkout() {
  git_with_hf_auth -C "${DATA_REPO_ROOT}" fetch origin "${DATA_REPO_BRANCH}" || return 1

  if [ "$(git -C "${DATA_REPO_ROOT}" rev-parse HEAD)" = \
    "$(git -C "${DATA_REPO_ROOT}" rev-parse "origin/${DATA_REPO_BRANCH}")" ]; then
    return 0
  fi

  if git -C "${DATA_REPO_ROOT}" merge-base --is-ancestor \
    "HEAD" "origin/${DATA_REPO_BRANCH}"; then
    if [ -n "$(git -C "${DATA_REPO_ROOT}" status --porcelain)" ]; then
      repository_log "[GIT ERROR] Origin advanced while the persistent checkout has uncommitted data."
      return 1
    fi
    git -C "${DATA_REPO_ROOT}" merge --ff-only "origin/${DATA_REPO_BRANCH}" || return 1
    return 0
  fi

  if git -C "${DATA_REPO_ROOT}" merge-base --is-ancestor \
    "origin/${DATA_REPO_BRANCH}" HEAD; then
    return 0
  fi

  repository_log "[GIT ERROR] The persistent checkout and origin have diverged; refusing to overwrite either history."
  return 1
}

migrate_legacy_upload_roots() {
  case "${MIGRATE_LEGACY_UPLOAD_ROOTS}" in
    true) ;;
    false)
      repository_log "[MIGRATE] Legacy upload-root migration is disabled for this run."
      return 0
      ;;
    *)
      repository_log "[GIT ERROR] MIGRATE_LEGACY_UPLOAD_ROOTS must be true or false."
      return 1
      ;;
  esac

  if [ -e "${DATA_REPO_MIGRATION_MARKER}" ]; then
    return 0
  fi

  local legacy_root
  for legacy_root in ${LEGACY_UPLOAD_ROOTS}; do
    if [ -d "${legacy_root}" ]; then
      repository_log "[MIGRATE] Merging ${legacy_root} into ${DATA_REPO_ROOT}."
      cp -a "${legacy_root}/." "${DATA_REPO_ROOT}/" || return 1
    fi
  done
}

commit_and_push_locked() {
  local phase="$1"
  local scope="$2"
  local commit_message="ingestion ${phase}: ${scope} $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  git -C "${DATA_REPO_ROOT}" add -A || return 1
  if ! git -C "${DATA_REPO_ROOT}" diff --cached --quiet; then
    git -C "${DATA_REPO_ROOT}" commit -m "${commit_message}" || return 1
    repository_log "[GIT] Created checkpoint commit for ${scope}."
  else
    repository_log "[GIT] No new files to commit for ${scope}."
  fi

  if ! git_with_hf_auth -C "${DATA_REPO_ROOT}" push \
    origin "HEAD:${DATA_REPO_BRANCH}"; then
    repository_log "[GIT ERROR] Push was rejected or failed; local commits remain on the PVC."
    return 1
  fi
  repository_log "[GIT] ${phase} checkpoint pushed to ${DATA_REPO_URL}."
}

prepare_data_repository() {
  local prepare_status=0
  exec 8>"${DATA_REPO_LOCK_FILE}" || return 1
  flock -x 8 || {
    exec 8>&-
    return 1
  }

  if [ ! -d "${DATA_REPO_ROOT}/.git" ]; then
    clone_repository_checkout || prepare_status=$?
  fi
  if [ "${prepare_status}" -eq 0 ]; then
    validate_repository_checkout || prepare_status=$?
  fi
  if [ "${prepare_status}" -eq 0 ]; then
    refresh_repository_checkout || prepare_status=$?
  fi
  if [ "${prepare_status}" -eq 0 ]; then
    migrate_legacy_upload_roots || prepare_status=$?
  fi
  if [ "${prepare_status}" -eq 0 ]; then
    commit_and_push_locked "startup" "persistent dataset checkout" || prepare_status=$?
    if [ "${prepare_status}" -eq 0 ] \
      && [ "${MIGRATE_LEGACY_UPLOAD_ROOTS}" = "true" ] \
      && [ ! -e "${DATA_REPO_MIGRATION_MARKER}" ]; then
      touch "${DATA_REPO_MIGRATION_MARKER}" || prepare_status=$?
      if [ "${prepare_status}" -eq 0 ]; then
        repository_log "[MIGRATE] Legacy roots were preserved as recovery copies."
      fi
    fi
  fi

  flock -u 8 || true
  exec 8>&-
  return "${prepare_status}"
}

repository_checkpoint() {
  local phase="$1"
  local scope="$2"
  local checkpoint_status

  repository_log "[GIT] Waiting for the shared dataset repository lock."
  exec 8>"${DATA_REPO_LOCK_FILE}" || return 1
  flock -x 8 || {
    exec 8>&-
    return 1
  }
  commit_and_push_locked "${phase}" "${scope}"
  checkpoint_status=$?
  flock -u 8 || true
  exec 8>&-
  return "${checkpoint_status}"
}

repository_sync_main() {
  local command="${1:-}"
  case "${command}" in
    prepare)
      [ "$#" -eq 1 ] || {
        repository_log "[GIT ERROR] Usage: repository-sync.sh prepare"
        return 2
      }
      prepare_data_repository
      ;;
    checkpoint)
      [ "$#" -eq 3 ] || {
        repository_log "[GIT ERROR] Usage: repository-sync.sh checkpoint PHASE SCOPE"
        return 2
      }
      repository_checkpoint "$2" "$3"
      ;;
    *)
      repository_log "[GIT ERROR] Expected prepare or checkpoint command."
      return 2
      ;;
  esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -uo pipefail
  repository_sync_main "$@"
  exit $?
fi
