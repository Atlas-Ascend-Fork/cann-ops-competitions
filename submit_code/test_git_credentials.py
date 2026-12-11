# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Exercise actual clone/push shell snippets with synthetic credentials."""

import base64
import http.server
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

SOURCE = Path(__file__).with_name("submit_code.sh").read_text()
TOKEN = "synthetic-credential-for-local-test"
BASH = shutil.which("bash")


def section(start, end):
    begin = SOURCE.index(start)
    return SOURCE[begin : SOURCE.index(end, begin)]


AUTH = ""
if "git_with_token() {" in SOURCE:
    begin = SOURCE.index("git_with_token() {")
    AUTH = SOURCE[begin : SOURCE.index("\n}", begin) + 2] + "\n"
SETUP = section('CURL_CONFIG="${TMPDIR}/.curl_config"', "for cmd in")
URLS = section("FORK_PUBLIC_URL=", "# Step 4:")
CLONE = section('info "克隆 fork..."', 'git -C "$REPO_DIR" remote set-url')
PUSH = section('info "推送到 fork..."', "# Step 8:")
HELPERS = 'set -euo pipefail\ninfo() { :; }\nerror() { printf "%s\\n" "$*" >&2; exit 1; }\ntimeout() { shift; "$@"; }\n'


class TestGitCredentialTransport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.capture = self.root / "capture.json"
        self.environment = os.environ.copy()
        self.environment.update(
            TMPDIR=str(self.root),
            GC_TOKEN=TOKEN,
            GC_LOGIN_NAME="synthetic-user",
            REPO_OWNER="cann",
            REPO_NAME="synthetic-repo",
            REPO_DIR=str(self.root / "repo"),
            PR_BRANCH="submit/synthetic/op",
            GIT_UA="synthetic-test",
            GIT_TIMEOUT="5",
            PR_EXPECTED_HEAD="",
            MOCK_CAPTURE=str(self.capture),
            MOCK_EXIT="0",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
        )
        mock = self.bin / "git"
        mock.write_text(
            "#!"
            + os.sys.executable
            + "\n"
            + r"""
import json, os, subprocess, sys
askpass = os.environ.get("GIT_ASKPASS")
answers = []
if askpass:
    for prompt in ("Username for local fixture", "Password for local fixture"):
        result = subprocess.run([askpass, prompt], capture_output=True, text=True, check=True)
        answers.append(result.stdout.rstrip("\n"))
record = {"args": sys.argv[1:], "answers": answers,
          "askpass": askpass, "terminal_prompt": os.environ.get("GIT_TERMINAL_PROMPT")}
with open(os.environ["MOCK_CAPTURE"], "w") as output:
    json.dump(record, output)
if int(os.environ["MOCK_EXIT"]):
    print("synthetic git failure: " + " ".join(sys.argv[1:]), file=sys.stderr)
sys.exit(int(os.environ["MOCK_EXIT"]))
"""
        )
        mock.chmod(0o700)
        self.environment["PATH"] = (
            str(self.bin) + os.pathsep + os.environ.get("PATH", "")
        )

    def run_snippet(self, snippet):
        return subprocess.run(
            [BASH, "-c", HELPERS + AUTH + SETUP + URLS + snippet],
            env=self.environment,
            capture_output=True,
            text=True,
        )

    def assert_credentials_hidden(self, result):
        record = json.loads(self.capture.read_text())
        self.assertNotIn(TOKEN, " ".join(record.get("args", [])))
        self.assertNotIn(TOKEN, result.stdout + result.stderr)
        self.assertEqual(record.get("answers", []), ["oauth2", TOKEN])
        self.assertEqual(record.get("terminal_prompt"), "0")
        askpass = Path(record.get("askpass", ""))
        self.assertNotIn(TOKEN, askpass.read_text())
        self.assertEqual(stat.S_IMODE(askpass.stat().st_mode), 0o700)

    def test_clone_uses_hidden_credentials(self):
        result = self.run_snippet(CLONE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_credentials_hidden(result)

    def test_push_uses_hidden_credentials(self):
        result = self.run_snippet(PUSH)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_credentials_hidden(result)

    def test_failed_clone_does_not_echo_credential_url(self):
        self.environment["MOCK_EXIT"] = "3"
        result = self.run_snippet(CLONE)
        self.assertNotEqual(result.returncode, 0)
        self.assert_credentials_hidden(result)

    def test_failed_push_does_not_echo_credential_url(self):
        self.environment["MOCK_EXIT"] = "3"
        result = self.run_snippet(PUSH)
        self.assertNotEqual(result.returncode, 0)
        self.assert_credentials_hidden(result)

    def test_native_git_authenticates_through_askpass(self):
        credentials = base64.b64encode(b"oauth2:" + TOKEN.encode()).decode()
        observed = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                authorization = self.headers.get("Authorization")
                observed.append(authorization)
                self.send_response(404 if authorization else 401)
                if not authorization:
                    self.send_header(
                        "WWW-Authenticate", 'Basic realm="synthetic-local-fixture"'
                    )
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            environment = self.environment.copy()
            environment["PATH"] = os.environ.get("PATH", "")
            environment["NO_PROXY"] = "127.0.0.1,localhost"
            environment["no_proxy"] = "127.0.0.1,localhost"
            port = server.server_address[1]
            urls = f'FORK_PUBLIC_URL="http://127.0.0.1:{port}/fixture.git"\nFORK_AUTH_URL="http://oauth2:${{GC_TOKEN}}@127.0.0.1:{port}/fixture.git"\n'
            result = subprocess.run(
                [BASH, "-c", HELPERS + AUTH + SETUP + urls + CLONE],
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(
                result.returncode, 0
            )  # Deliberate 404 after authentication.
            self.assertIn("Basic " + credentials, observed)
            self.assertNotIn(TOKEN, result.stdout + result.stderr)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    unittest.main()
