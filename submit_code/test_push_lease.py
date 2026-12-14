# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

GIT = shutil.which("git")
BASH = shutil.which("bash")
BRANCH = "submit/test-team/test-op"
SOURCE = Path(__file__).with_name("submit_code.sh").read_text()
SNAPSHOT_START = SOURCE.index('PR_BRANCH="submit/')
SNAPSHOT_END = SOURCE.index('info "创建分支:')
SNAPSHOT = SOURCE[SNAPSHOT_START:SNAPSHOT_END]
PUSH_START = SOURCE.index('info "推送到 fork..."')
PUSH_END = SOURCE.index("# Step 8:", PUSH_START)
PUSH = SOURCE[PUSH_START:PUSH_END]


def git(directory, *args):
    return subprocess.run(
        [GIT, "-C", str(directory), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class TestSubmissionPushLease(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.remote = self.root / "remote.git"
        self.seed = self.root / "seed"
        self.local = self.root / "submission"
        git(self.root, "init", "--bare", "--initial-branch=main", str(self.remote))
        git(self.root, "init", "--initial-branch=main", str(self.seed))
        self.configure_identity(self.seed)
        self.commit_file(self.seed, "base.txt")
        git(self.seed, "remote", "add", "origin", str(self.remote))
        git(self.seed, "push", "origin", "main")

    def configure_identity(self, directory):
        git(directory, "config", "user.name", "test")
        git(directory, "config", "user.email", "test@example.invalid")

    def commit_file(self, directory, filename):
        (directory / filename).write_text(filename + "\n")
        git(directory, "add", filename)
        git(directory, "commit", "-m", filename)

    def prepare_submission(self, existing):
        if existing:
            git(self.seed, "checkout", "-b", BRANCH)
            self.commit_file(self.seed, "original.txt")
            git(self.seed, "push", "origin", BRANCH)
            git(self.seed, "checkout", "main")
        git(self.root, "clone", str(self.remote), str(self.local))
        self.configure_identity(self.local)
        environment = os.environ.copy()
        environment.update(
            TEAM_DIR_NAME="test-team", OP_BASE_NAME="test-op", REPO_DIR=str(self.local)
        )
        snapshot = subprocess.run(
            [BASH, "-c", SNAPSHOT + 'printf "%s" "${PR_EXPECTED_HEAD-}"'],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        git(self.local, "checkout", "-b", BRANCH, "origin/main")
        self.commit_file(self.local, "submission.txt")
        return snapshot

    def concurrent_submission(self, existing):
        if existing:
            git(self.seed, "checkout", BRANCH)
        else:
            git(self.seed, "checkout", "-b", BRANCH)
        self.commit_file(self.seed, "concurrent.txt")
        git(self.seed, "push", "origin", BRANCH)
        return git(self.seed, "rev-parse", "HEAD")

    def push_submission(self, snapshot):
        environment = os.environ.copy()
        environment.update(
            REPO_DIR=str(self.local),
            FORK_PUBLIC_URL=str(self.remote),
            PR_BRANCH=BRANCH,
            PR_EXPECTED_HEAD=snapshot,
            GIT_UA="test",
            GIT_TIMEOUT="30",
        )
        helpers = 'set -euo pipefail\ninfo() { :; }\nerror() { printf "%s\n" "$*" >&2; exit 1; }\ngit_with_token() { git "$@"; }\n'
        return subprocess.run(
            [BASH, "-c", helpers + PUSH],
            env=environment,
            capture_output=True,
            text=True,
        )

    def remote_head(self):
        return git(self.remote, "rev-parse", "refs/heads/" + BRANCH)

    def test_unchanged_branch_can_be_replaced(self):
        snapshot = self.prepare_submission(existing=True)
        result = self.push_submission(snapshot)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.remote_head(), git(self.local, "rev-parse", "HEAD"))

    def test_concurrent_update_is_preserved(self):
        snapshot = self.prepare_submission(existing=True)
        concurrent_head = self.concurrent_submission(existing=True)
        result = self.push_submission(snapshot)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.remote_head(), concurrent_head)

    def test_new_branch_can_be_created(self):
        snapshot = self.prepare_submission(existing=False)
        result = self.push_submission(snapshot)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.remote_head(), git(self.local, "rev-parse", "HEAD"))

    def test_concurrent_branch_creation_is_preserved(self):
        snapshot = self.prepare_submission(existing=False)
        concurrent_head = self.concurrent_submission(existing=False)
        result = self.push_submission(snapshot)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.remote_head(), concurrent_head)


if __name__ == "__main__":
    unittest.main()
