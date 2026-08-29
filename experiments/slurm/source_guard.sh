#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "source_guard.sh must be sourced" >&2
    exit 2
fi

# Verify that a job is reading the intended source revision. Quest compute
# nodes do not install Git, so detached linked worktrees need a metadata-only
# fallback. The fallback deliberately rejects ordinary branch worktrees because
# it cannot check their dirty state without Git.
verify_source_checkout() {
    local repo_root=$1
    local expected_commit=$2
    local actual_commit=""
    local git_executable=""

    if command -v git >/dev/null 2>&1; then
        git_executable=$(command -v git)
        actual_commit=$("${git_executable}" -C "${repo_root}" rev-parse HEAD)
        if [[ -n "$("${git_executable}" -C "${repo_root}" status --porcelain -- experiments tests)" ]]; then
            echo "Refusing to run with uncommitted experiment or test changes" >&2
            return 1
        fi
    else
        local git_pointer="${repo_root}/.git"
        local git_dir=""
        local head_value=""

        if [[ ! -f "${git_pointer}" ]]; then
            echo "Git is unavailable and ${repo_root} is not a detached linked worktree" >&2
            return 1
        fi
        git_dir=$(sed -n 's/^gitdir: //p' "${git_pointer}")
        if [[ -z "${git_dir}" || ! -f "${git_dir}/HEAD" ]]; then
            echo "Cannot resolve linked-worktree metadata from ${git_pointer}" >&2
            return 1
        fi
        head_value=$(<"${git_dir}/HEAD")
        if [[ ! "${head_value}" =~ ^[0-9a-f]{40}$ ]]; then
            echo "Compute-node fallback requires a detached worktree HEAD, got: ${head_value}" >&2
            return 1
        fi
        actual_commit=${head_value}
        echo "Git unavailable; verified detached worktree metadata directly"
    fi

    if [[ -n "${expected_commit}" && "${actual_commit}" != "${expected_commit}" ]]; then
        echo "Expected experiment commit ${expected_commit}, found ${actual_commit}" >&2
        return 1
    fi
    VERIFIED_SOURCE_COMMIT=${actual_commit}
    export VERIFIED_SOURCE_COMMIT
}
