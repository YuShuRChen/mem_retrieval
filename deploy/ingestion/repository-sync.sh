#!/usr/bin/env bash

# Shared Git lifecycle for the persistent Hugging Face dataset checkout.

repository_sync_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_project_root="$(cd "${repository_sync_dir}/../.." && pwd)"
repository_state_root="${INGESTION_STATE_ROOT:-${repository_project_root}/data/ingestion-state}"
DATA_REPO_ROOT="${DATA_REPO_ROOT:-${repository_project_root}/data/four_pass_ingestion}"
DATA_REPO_URL="${DATA_REPO_URL:-https://huggingface.co/datasets/${HF_DATASET_REPO:-TGMR/four_pass_ingestion}}"
DATA_REPO_BRANCH="${DATA_REPO_BRANCH:-main}"
DATA_REPO_ARTIFACTS_BRANCH="${DATA_REPO_ARTIFACTS_BRANCH:-${DATA_REPO_BRANCH}-artifacts}"
DATA_REPO_LOCK_FILE="${DATA_REPO_LOCK_FILE:-${repository_state_root}/repository.lock}"
DATA_REPO_MIGRATION_MARKER="${DATA_REPO_MIGRATION_MARKER:-${repository_state_root}/repository.migrated}"
LEGACY_UPLOAD_ROOTS="${LEGACY_UPLOAD_ROOTS:-}"
MIGRATE_LEGACY_UPLOAD_ROOTS="${MIGRATE_LEGACY_UPLOAD_ROOTS:-false}"
DATA_REPO_GIT_NAME="${DATA_REPO_GIT_NAME:-Ingestion runner}"
DATA_REPO_GIT_EMAIL="${DATA_REPO_GIT_EMAIL:-noreply@localhost}"
DATA_REPO_INSTALL_LFS="${DATA_REPO_INSTALL_LFS:-true}"
DATA_REPO_PUBLISH_ON_STARTUP="${DATA_REPO_PUBLISH_ON_STARTUP:-true}"
DATA_REPO_PUBLISH_ARTIFACTS="${DATA_REPO_PUBLISH_ARTIFACTS:-true}"
DATA_REPO_REINITIALIZE_AFTER_COMPACTION="${DATA_REPO_REINITIALIZE_AFTER_COMPACTION:-false}"
DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT="${DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT:-true}"
DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION="${DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION:-true}"
DATA_REPO_DIRTY_ROOT="${DATA_REPO_DIRTY_ROOT:-${DATA_REPO_ROOT}.dirty}"
DATA_REPO_PRIMARY_PREFIX="${DATA_REPO_PRIMARY_PREFIX:-}"
REPOSITORY_LOCK_FORCE_PYTHON="${REPOSITORY_LOCK_FORCE_PYTHON:-false}"
REPOSITORY_LOCK_BACKEND=""
REPOSITORY_LOCK_PID=""
REPOSITORY_LOCK_READY=""

repository_lock_acquire() {
  mkdir -p "$(dirname "${DATA_REPO_LOCK_FILE}")" || return 1
  exec 8>"${DATA_REPO_LOCK_FILE}" || return 1
  if [ "${REPOSITORY_LOCK_FORCE_PYTHON}" != true ] \
    && command -v flock >/dev/null 2>&1; then
    flock -x 8 || {
      exec 8>&-
      return 1
    }
    REPOSITORY_LOCK_BACKEND="flock"
    return 0
  fi

  REPOSITORY_LOCK_READY="${DATA_REPO_LOCK_FILE}.ready.$$"
  command rm -f -- "${REPOSITORY_LOCK_READY}"
  "${PYTHON:-python3}" "${repository_sync_dir}/file_lock.py" \
    --path "${DATA_REPO_LOCK_FILE}" \
    --ready "${REPOSITORY_LOCK_READY}" \
    --parent-pid "$$" &
  REPOSITORY_LOCK_PID=$!
  while [ ! -e "${REPOSITORY_LOCK_READY}" ]; do
    if ! kill -0 "${REPOSITORY_LOCK_PID}" 2>/dev/null; then
      wait "${REPOSITORY_LOCK_PID}" || true
      REPOSITORY_LOCK_PID=""
      REPOSITORY_LOCK_READY=""
      exec 8>&-
      return 1
    fi
    sleep 0.05
  done
  command rm -f -- "${REPOSITORY_LOCK_READY}"
  REPOSITORY_LOCK_BACKEND="python-fcntl"
}

repository_lock_release() {
  case "${REPOSITORY_LOCK_BACKEND}" in
    flock)
      flock -u 8 || true
      ;;
    python-fcntl)
      if [ -n "${REPOSITORY_LOCK_PID}" ]; then
        kill "${REPOSITORY_LOCK_PID}" 2>/dev/null || true
        wait "${REPOSITORY_LOCK_PID}" 2>/dev/null || true
      fi
      [ -z "${REPOSITORY_LOCK_READY}" ] \
        || command rm -f -- "${REPOSITORY_LOCK_READY}"
      ;;
  esac
  exec 8>&-
  REPOSITORY_LOCK_BACKEND=""
  REPOSITORY_LOCK_PID=""
  REPOSITORY_LOCK_READY=""
}

repository_log() {
  if declare -F log >/dev/null 2>&1; then
    log "$*"
  else
    printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
  fi
}

publication_layout() {
  local configured
  configured="${DATA_REPO_PUBLICATION_LAYOUT:-}"
  if [ -z "${configured}" ]; then
    configured="$(git -C "${DATA_REPO_ROOT}" config --get ingestion.publicationLayout 2>/dev/null || true)"
  fi
  case "${configured}" in
    ""|legacy) printf '%s' legacy ;;
    split_archives_v1) printf '%s' split_archives_v1 ;;
    *) repository_log "[GIT ERROR] Unsupported publication layout." >&2; return 1 ;;
  esac
}

split_publication() {
  local script_dir
  local lfs_args=()
  local artifact_args=()
  if [ "${DATA_REPO_INSTALL_LFS}" = true ]; then lfs_args=(--git-lfs); fi
  if [ "${DATA_REPO_PUBLISH_ARTIFACTS}" = false ]; then
    artifact_args=(--defer-artifacts)
  fi
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
  "${PYTHON:-python3}" "${script_dir}/publish_snapshot.py" \
    --repo "${DATA_REPO_ROOT}" --primary-branch "${DATA_REPO_BRANCH}" \
    --artifacts-branch "${DATA_REPO_ARTIFACTS_BRANCH}" \
    --primary-prefix "${DATA_REPO_PRIMARY_PREFIX}" \
    "${lfs_args[@]}" "${artifact_args[@]}" "$@"
}

rebuild_primary_source_snapshot() {
  split_publication --rebuild-source
}

adopt_rebuilt_primary_snapshot() {
  split_publication --adopt-rebuilt-source
}

git_with_hf_auth() {
  local credential_helper
  credential_helper='!f() { if [ "$1" = get ]; then echo "username=__token__"; echo "password=$HF_TOKEN"; fi; }; f'
  git \
    -c gc.auto=0 \
    -c maintenance.auto=false \
    -c credential.helper= \
    -c "credential.helper=${credential_helper}" \
    "$@"
}

fetch_repository_branch() {
  local attempt
  local delay
  local target="+refs/heads/${DATA_REPO_BRANCH}:refs/remotes/origin/${DATA_REPO_BRANCH}"
  for attempt in 1 2 3; do
    if git_with_hf_auth -c protocol.version=1 -C "${DATA_REPO_ROOT}" fetch \
      --no-tags --filter=blob:none origin "${target}"; then
      return 0
    fi
    if [ "${attempt}" -lt 3 ]; then
      delay=$((attempt * 5))
      repository_log "[GIT WARNING] Branch fetch failed (${attempt}/3); retrying in ${delay}s."
      sleep "${delay}"
    fi
  done
  repository_log "[GIT ERROR] Could not fetch ${DATA_REPO_BRANCH} after 3 attempts."
  return 1
}

clear_stale_repository_git_locks() {
  local git_dir="${DATA_REPO_ROOT}/.git"
  local lock_path
  local stale_locks=()
  # All repository-sync callers hold DATA_REPO_LOCK_FILE. A lock surviving at
  # startup therefore belongs to a terminated process, not a live checkpoint.
  while IFS= read -r -d '' lock_path; do
    stale_locks+=("${lock_path}")
  done < <(
    find "${git_dir}" -maxdepth 1 -type f -name '*.lock' -print0
    for lock_path in "${git_dir}/refs" "${git_dir}/logs"; do
      if [ -d "${lock_path}" ]; then
        find "${lock_path}" -type f -name '*.lock' -print0
      fi
    done
  )
  if [ "${#stale_locks[@]}" -eq 0 ]; then
    return 0
  fi
  repository_log "[GIT WARNING] Removing ${#stale_locks[@]} stale Git lock file(s) from terminated processes."
  command rm -f -- "${stale_locks[@]}"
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
  git -C "${DATA_REPO_ROOT}" config gc.auto 0 || return 1
  git -C "${DATA_REPO_ROOT}" config maintenance.auto false || return 1
  if [ "${DATA_REPO_INSTALL_LFS}" = "true" ]; then
    local lfs_hook="${DATA_REPO_ROOT}/.git/hooks/pre-push"
    if [ "$(git -C "${DATA_REPO_ROOT}" config --local --get filter.lfs.clean 2>/dev/null || true)" = 'git-lfs clean -- %f' ] \
      && [ "$(git -C "${DATA_REPO_ROOT}" config --local --get filter.lfs.smudge 2>/dev/null || true)" = 'git-lfs smudge -- %f' ] \
      && [ "$(git -C "${DATA_REPO_ROOT}" config --local --get filter.lfs.process 2>/dev/null || true)" = 'git-lfs filter-process' ] \
      && [ "$(git -C "${DATA_REPO_ROOT}" config --local --get filter.lfs.required 2>/dev/null || true)" = true ] \
      && [ -x "${lfs_hook}" ] \
      && command grep -q 'git lfs pre-push' "${lfs_hook}"; then
      repository_log "[GIT] Git LFS is already configured in the persistent checkout."
    else
      git -C "${DATA_REPO_ROOT}" lfs install --local >/dev/null || return 1
    fi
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
  local layout
  layout="$(publication_layout)" || return 1
  if [ "${layout}" = split_archives_v1 ]; then
    if [ "${DATA_REPO_REINITIALIZE_AFTER_COMPACTION}" = true ] \
      && [ -d "${DATA_REPO_ROOT}.git-backup-retention-v1" ]; then
      repository_log "[RETENTION] Preserved Git backup marks an interrupted compaction; deferring continuation validation to recovery."
      return 0
    fi
    split_publication --prepare
    return $?
  fi
  fetch_repository_branch || return 1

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

push_repository_commits() {
  local remote_info
  local remote_oid
  local target
  local pending_text
  local oid
  local index=0
  local batch=10
  local end
  local push_log
  local pending=()
  remote_info="$(git_with_hf_auth -C "${DATA_REPO_ROOT}" ls-remote --exit-code origin "refs/heads/${DATA_REPO_BRANCH}")" || return 1
  remote_oid="${remote_info%%[[:space:]]*}"
  target="$(git -C "${DATA_REPO_ROOT}" rev-parse HEAD)" || return 1
  if ! git -C "${DATA_REPO_ROOT}" cat-file -e "${remote_oid}^{commit}" 2>/dev/null; then
    git_with_hf_auth -C "${DATA_REPO_ROOT}" fetch origin "${DATA_REPO_BRANCH}" || return 1
  fi
  if ! git -C "${DATA_REPO_ROOT}" merge-base --is-ancestor "${remote_oid}" "${target}"; then
    repository_log "[GIT ERROR] Remote is not an ancestor of local HEAD; refusing to overwrite history."
    return 1
  fi
  pending_text="$(git -C "${DATA_REPO_ROOT}" rev-list --reverse --ancestry-path --first-parent "${remote_oid}..${target}")" || return 1
  if [ -z "${pending_text}" ]; then
    repository_log "[GIT] Remote already contains the committed checkpoint."
    return 0
  fi
  while IFS= read -r oid; do pending+=("${oid}"); done <<<"${pending_text}"
  push_log="$(mktemp)" || return 1
  # Large four-day backlogs can exceed the HTTP gateway's request deadline.
  # Each successful fast-forward batch remains uploaded if a later one fails.
  while [ "${index}" -lt "${#pending[@]}" ]; do
    end=$((index + batch - 1))
    if [ "${end}" -ge "${#pending[@]}" ]; then end=$((${#pending[@]} - 1)); fi
    oid="${pending[${end}]}"
    repository_log "[GIT] Uploading commits $((index + 1))-$((end + 1))/${#pending[@]}."
    if git_with_hf_auth -c gc.auto=0 -c maintenance.auto=false -C "${DATA_REPO_ROOT}" push origin "${oid}:refs/heads/${DATA_REPO_BRANCH}" >"${push_log}" 2>&1; then
      command cat "${push_log}"
      index=$((end + 1))
    else
      command cat "${push_log}" >&2
      if command grep -q 'Your push was rejected because it contains too many files' "${push_log}"; then
        repository_log "[GIT ERROR] Hugging Face file-count limit requires intervention; smaller push batches cannot fix it."
        command rm -f -- "${push_log}"
        return 1
      elif [ "${batch}" -gt 1 ]; then
        batch=$((batch / 2))
        repository_log "[GIT WARNING] Batch push failed; reducing to ${batch} commit(s)."
      else
        repository_log "[GIT ERROR] Single-commit push failed; remaining commits stay on the PVC."
        command rm -f -- "${push_log}"
        return 1
      fi
    fi
  done
  command rm -f -- "${push_log}"
  return 0
}

create_checkpoint_commit() {
  local commit_message="$1"
  local parent_oid
  local tree_oid
  local commit_oid
  parent_oid="$(git -C "${DATA_REPO_ROOT}" rev-parse HEAD)" || return 1
  tree_oid="$(git -C "${DATA_REPO_ROOT}" write-tree)" || return 1
  commit_oid="$(
    printf '%s\n' "${commit_message}" |
      git -C "${DATA_REPO_ROOT}" commit-tree "${tree_oid}" -p "${parent_oid}"
  )" || return 1
  git -C "${DATA_REPO_ROOT}" update-ref \
    -m "${commit_message}" HEAD "${commit_oid}" "${parent_oid}"
}

commit_and_push_locked() {
  local phase="$1"
  local scope="$2"
  local commit_message="ingestion ${phase}: ${scope} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  local layout
  layout="$(publication_layout)" || return 1

  # The persistent PVC is already the authoritative live working copy. When
  # split publication is explicitly deferred at startup, do not scan and
  # commit the entire worktree merely to create another snapshot on that same
  # PVC. Periodic/final checkpoints still commit and publish normally.
  if [ "${layout}" = split_archives_v1 ] \
    && [ "${phase}" = startup ] \
    && [ "${DATA_REPO_PUBLISH_ON_STARTUP}" = false ]; then
    repository_log "[GIT] Startup checkpoint deferred to the periodic checkpoint."
    return 0
  fi

  # Drain durable data before scanning a large, concurrently changing worktree.
  if [ "${layout}" = legacy ]; then push_repository_commits || return 1; fi
  local snapshot_status=0
  local attempt
  local stage_error
  local diff_status
  local dirty_snapshot=""
  local dirty_paths=()
  local incremental_checkpoint=false
  local journal_state="uninitialized"
  if [ "${layout}" = split_archives_v1 ] \
    && { [ "${phase}" = periodic ] \
      || { [ "${phase}" = final ] \
        && [ "${DATA_REPO_PUBLISH_ARTIFACTS}" = false ]; }; }; then
    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
    journal_state="$(
      "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" state \
        --root "${DATA_REPO_DIRTY_ROOT}"
    )" || return 1
    if [ "${journal_state}" = initialized ]; then
      incremental_checkpoint=true
      dirty_snapshot="$(mktemp)" || return 1
      "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" snapshot \
        --root "${DATA_REPO_DIRTY_ROOT}" --output "${dirty_snapshot}" || return 1
      while IFS= read -r dirty_path; do
        [ -n "${dirty_path}" ] && dirty_paths+=("${dirty_path}")
      done < <(
        "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" paths \
          --snapshot "${dirty_snapshot}"
      )
    elif [ "${journal_state}" != uninitialized ]; then
      repository_log "[GIT ERROR] Invalid dirty-journal state: ${journal_state}"
      return 1
    else
      repository_log "[GIT] Running one full checkpoint to initialize incremental tracking."
    fi
  elif [ "${layout}" = split_archives_v1 ]; then
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
  fi
  if [ "${layout}" = split_archives_v1 ] \
    && [ "${DATA_REPO_PUBLISH_ARTIFACTS}" = true ]; then
    local retention_script
    retention_script="${script_dir}/../../src/methods/tag_graph/ingestion/artifact_retention.py"
    if [ "${incremental_checkpoint}" = true ]; then
      "${PYTHON:-python3}" "${retention_script}" bundle-dirty \
        --repo "${DATA_REPO_ROOT}" --snapshot "${dirty_snapshot}" \
        >/dev/null || return 1
    else
      "${PYTHON:-python3}" "${retention_script}" bundle-all \
        --repo "${DATA_REPO_ROOT}" >/dev/null || return 1
    fi
  elif [ "${layout}" = split_archives_v1 ]; then
    repository_log "[RETENTION] Auxiliary publication is deferred; skipping checkpoint-time resume bundling."
  fi
  stage_error="$(mktemp)" || return 1
  # Workers replace/delete cache files without taking the Git checkpoint lock.
  # Retry that narrow race, but never hide permission, disk, or index errors.
  for attempt in 1 2 3; do
    if [ "${incremental_checkpoint}" = true ] && [ "${#dirty_paths[@]}" -eq 0 ]; then
      repository_log "[GIT] No dirty case paths require staging."
      snapshot_status=0
      break
    fi
    local stage_command=(git -c gc.auto=0 -c maintenance.auto=false -C "${DATA_REPO_ROOT}" add -A)
    if [ "${incremental_checkpoint}" = true ]; then
      stage_command+=(-- "${dirty_paths[@]}")
    fi
    if LC_ALL=C "${stage_command[@]}" 2>"${stage_error}"; then
      snapshot_status=0
      break
    fi
    snapshot_status=1
    command cat "${stage_error}" >&2
    if ! LC_ALL=C command grep -Eq 'unable to stat .*No such file or directory|unable to open .*No such file or directory|disappeared while reading' "${stage_error}"; then
      break
    fi
    repository_log "[GIT WARNING] Files changed during staging; retry ${attempt}/3."
    if [ "${attempt}" -lt 3 ]; then sleep 1; fi
  done
  command rm -f -- "${stage_error}"
  if [ "${snapshot_status}" -eq 0 ]; then
    if git -C "${DATA_REPO_ROOT}" diff --cached --quiet; then
      diff_status=0
    else
      diff_status=$?
    fi
    case "${diff_status}" in
      0) repository_log "[GIT] No new files to commit for ${scope}." ;;
      1)
        # Porcelain `git commit` refreshes the entire multi-million-file
        # worktree even though the dirty journal already staged an exact
        # snapshot. Build the commit directly from that index instead.
        if create_checkpoint_commit "${commit_message}"; then
          repository_log "[GIT] Created checkpoint commit for ${scope}."
        else
          snapshot_status=1
        fi
        ;;
      *) snapshot_status=1 ;;
    esac
  fi
  if [ "${snapshot_status}" -ne 0 ]; then
    repository_log "[GIT WARNING] New snapshot failed; still uploading previously committed data."
  fi

  if [ "${layout}" = split_archives_v1 ]; then
    if [ "${phase}" = startup ]; then
      split_publication --allow-empty || return 1
    elif [ "${incremental_checkpoint}" = true ]; then
      split_publication --changed-paths-file "${dirty_snapshot}" || return 1
    else
      split_publication || return 1
    fi
  elif ! push_repository_commits; then
    repository_log "[GIT ERROR] Push was rejected or failed; local commits remain on the PVC."
    return 1
  fi
  if [ "${snapshot_status}" -eq 0 ] \
    && [ "${layout}" = split_archives_v1 ] \
    && [ "${incremental_checkpoint}" = false ]; then
    "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" initialize \
      --root "${DATA_REPO_DIRTY_ROOT}" || return 1
  fi
  if [ -n "${dirty_snapshot}" ] && [ "${snapshot_status}" -eq 0 ]; then
    "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" clear \
      --root "${DATA_REPO_DIRTY_ROOT}" --snapshot "${dirty_snapshot}" >/dev/null \
      || return 1
  fi
  [ -z "${dirty_snapshot}" ] || command rm -f -- "${dirty_snapshot}"
  repository_log "[GIT] ${phase} checkpoint pushed to ${DATA_REPO_URL}."
  return "${snapshot_status}"
}

compact_repository_artifacts() {
  local script_dir
  local status=0
  local layout
  layout="$(publication_layout)" || return 1
  if [ "${layout}" != split_archives_v1 ]; then
    repository_log "[GIT ERROR] Artifact compaction requires split_archives_v1."
    return 1
  fi
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
  local retention_script
  retention_script="${script_dir}/../../src/methods/tag_graph/ingestion/artifact_retention.py"
  repository_lock_acquire || return 1
  if [ "${DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT}" = true ]; then
    repository_log "[RETENTION] Bundling existing resume state without assuming legacy cases are complete."
    "${PYTHON:-python3}" "${retention_script}" bundle-all \
      --repo "${DATA_REPO_ROOT}" >/dev/null || status=$?
  elif [ "${DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT}" = false ]; then
    # Retain legacy working files on the PVC, but keep them out of the fresh
    # primary snapshot. Cases compact themselves when a run revisits them;
    # cold archival of untouched historical cases can happen independently.
    repository_log "[RETENTION] Deferring historical bundles; installing the managed ignore policy only."
    "${PYTHON:-python3}" "${retention_script}" install-ignore \
      --repo "${DATA_REPO_ROOT}" >/dev/null || status=$?
  else
    repository_log "[GIT ERROR] DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT must be true or false."
    status=1
  fi
  local backup_git=""
  local rebuilt_source_snapshot=false
  if [ "${status}" -eq 0 ] \
    && [ "${DATA_REPO_REINITIALIZE_AFTER_COMPACTION}" = true ]; then
    backup_git="${DATA_REPO_ROOT}.git-backup-retention-v1"
    if [ -e "${backup_git}" ]; then
      if [ "${DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT}" != false ] \
        || [ "${DATA_REPO_PUBLISH_ARTIFACTS}" != false ]; then
        repository_log "[GIT ERROR] Refusing to overwrite Git backup ${backup_git}."
        status=1
      else
        repository_log "[RETENTION] Resuming interrupted source reinitialization with the preserved Git backup."
        command rm -rf -- "${DATA_REPO_ROOT}/.git"
      fi
    elif ! mv "${DATA_REPO_ROOT}/.git" "${backup_git}"; then
      status=1
    fi
    if [ "${status}" -eq 0 ] && ! git -C "${DATA_REPO_ROOT}" init \
      --initial-branch="${DATA_REPO_BRANCH}"; then
      status=1
    elif [ "${status}" -eq 0 ]; then
      git -C "${DATA_REPO_ROOT}" config user.name "${DATA_REPO_GIT_NAME}" || status=$?
      git -C "${DATA_REPO_ROOT}" config user.email "${DATA_REPO_GIT_EMAIL}" || status=$?
      git -C "${DATA_REPO_ROOT}" config gc.auto 0 || status=$?
      git -C "${DATA_REPO_ROOT}" config maintenance.auto false || status=$?
      git -C "${DATA_REPO_ROOT}" config ingestion.publicationLayout split_archives_v1 || status=$?
      git -C "${DATA_REPO_ROOT}" remote add origin "${DATA_REPO_URL}" || status=$?
      if [ "${status}" -eq 0 ] \
        && [ "${DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT}" = false ] \
        && [ "${DATA_REPO_PUBLISH_ARTIFACTS}" = false ]; then
        rebuild_primary_source_snapshot || status=$?
        if [ "${status}" -eq 0 ]; then
          rebuilt_source_snapshot=true
        fi
      fi
    fi
  elif [ "${status}" -eq 0 ]; then
    # Rebuild the index so ignored raw caches, audits, diagnostics, and logs no
    # longer participate in Git checkpoints. Working files remain on the PVC.
    git -C "${DATA_REPO_ROOT}" read-tree --empty || status=$?
  fi
  if [ "${status}" -eq 0 ] && [ "${rebuilt_source_snapshot}" = false ]; then
    git -c gc.auto=0 -c maintenance.auto=false \
      -C "${DATA_REPO_ROOT}" add -A || status=$?
  fi
  if [ "${status}" -eq 0 ] && [ "${rebuilt_source_snapshot}" = false ]; then
    git -c gc.auto=0 -c maintenance.auto=false \
      -C "${DATA_REPO_ROOT}" commit \
      -m "Compact ingestion resume and cold artifacts $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      || status=$?
  fi
  if [ "${status}" -ne 0 ] && [ -n "${backup_git}" ] \
    && [ -d "${backup_git}" ]; then
    command rm -rf -- "${DATA_REPO_ROOT}/.git"
    mv "${backup_git}" "${DATA_REPO_ROOT}/.git" || true
  fi
  if [ "${status}" -eq 0 ]; then
    if [ "${rebuilt_source_snapshot}" = true ]; then
      adopt_rebuilt_primary_snapshot || status=$?
    else
      split_publication || status=$?
    fi
  fi
  if [ "${status}" -eq 0 ]; then
    "${PYTHON:-python3}" "${script_dir}/dirty_paths.py" initialize \
      --root "${DATA_REPO_DIRTY_ROOT}" || status=$?
  fi
  if [ "${status}" -eq 0 ] && [ -n "${backup_git}" ] \
    && [ "${DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION}" = true ]; then
    command rm -rf -- "${backup_git}"
    repository_log "[RETENTION] Discarded superseded local Git history after durable primary publication."
  elif [ "${status}" -eq 0 ] && [ -n "${backup_git}" ] \
    && [ "${DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION}" = false ]; then
    repository_log "[RETENTION] Deferred deletion of superseded Git history at ${backup_git}."
  elif [ "${status}" -eq 0 ] && [ -n "${backup_git}" ]; then
    repository_log "[GIT ERROR] DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION must be true or false."
    status=1
  elif [ "${status}" -ne 0 ] && [ -n "${backup_git}" ] \
    && [ -d "${backup_git}" ]; then
    repository_log "[GIT WARNING] Retained prior Git directory at ${backup_git}."
  fi
  repository_lock_release
  return "${status}"
}

prepare_data_repository() {
  local prepare_status=0
  repository_lock_acquire || return 1

  if [ ! -d "${DATA_REPO_ROOT}/.git" ]; then
    clone_repository_checkout || prepare_status=$?
  fi
  if [ "${prepare_status}" -eq 0 ]; then
    clear_stale_repository_git_locks || prepare_status=$?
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

  repository_lock_release
  return "${prepare_status}"
}

repository_checkpoint() {
  local phase="$1"
  local scope="$2"
  local checkpoint_status

  repository_log "[GIT] Waiting for the shared dataset repository lock."
  repository_lock_acquire || return 1
  commit_and_push_locked "${phase}" "${scope}"
  checkpoint_status=$?
  repository_lock_release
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
    compact)
      if [ "$#" -ne 1 ]; then
        repository_log "[GIT ERROR] Usage: repository-sync.sh compact"
        return 2
      fi
      compact_repository_artifacts
      ;;
    *)
      repository_log "[GIT ERROR] Expected prepare, checkpoint, or compact command."
      return 2
      ;;
  esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -uo pipefail
  repository_sync_main "$@"
  exit $?
fi
