# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Run the actual generated API helper with controlled curl outcomes."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest


SOURCE = Path(__file__).with_name("submit_code.sh")
MOCK_CURL = r"""#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
root = Path(os.environ["API_TEST_DIR"])
count_file = root / "calls"
count = int(count_file.read_text()) if count_file.exists() else 0
count_file.write_text(str(count + 1))
events = json.loads((root / "events.json").read_text())
event = events[min(count, len(events) - 1)]
print(event["output"], end="")
print("controlled curl fixture", file=sys.stderr)
sys.exit(event["exit_code"])
"""


def event(code, output):
    return {"exit_code": code, "output": output}


def run_helper(events, method="GET", url="http://fixture.invalid/read"):
    source = SOURCE.read_text()
    marker = "cat > \"$API_CALL_SCRIPT\" << 'ACEOF'\n"
    _, separator, tail = source.partition(marker)
    if not separator:
        raise RuntimeError("API helper heredoc is missing")
    helper, separator, _ = tail.partition("\nACEOF\n")
    if not separator:
        raise RuntimeError("API helper heredoc is incomplete")
    with tempfile.TemporaryDirectory(prefix="cann-api-retry-") as tmp:
        root = Path(tmp)
        script = root / "api_call.sh"
        script.write_text(helper + "\n")
        config = root / "curl.conf"
        config.write_text("")
        response = root / "response"
        errors = root / "errors"
        env = os.environ.copy()
        env.update(_API_RETRY="3", _API_DELAY="0", _CONN_TIMEOUT="1", _API_MAX="3")
        for key in tuple(env):
            if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
                env.pop(key)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        if events is not None:
            mock = root / "curl"
            mock.write_text(MOCK_CURL)
            mock.chmod(0o700)
            (root / "events.json").write_text(json.dumps(events))
            env["API_TEST_DIR"] = str(root)
            env["PATH"] = str(root) + os.pathsep + env["PATH"]
        completed = subprocess.run(
            ["bash", str(script), method, url, str(config), str(response), str(errors)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = response.read_text() if response.exists() else ""
        calls = int((root / "calls").read_text()) if events is not None else None
        return completed.returncode, output, calls, errors.exists()


class FlakyHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.request_count += 1
        if self.server.request_count < 3:
            self.connection.close()
            return
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class TestApiTransportRetry(unittest.TestCase):
    def assert_result(self, events, expected, method="GET"):
        actual = run_helper(events, method)
        self.assertEqual(actual, (*expected, False))

    def test_get_transport_errors_retry_then_succeed(self):
        for code in (6, 7, 28, 56):
            with self.subTest(curl_exit=code):
                self.assert_result(
                    [event(code, "\n000"), event(0, '{"ok":true}\n200')],
                    (0, '{"ok":true}\n200\n', 2),
                )

    def test_partial_get_response_is_discarded(self):
        for code, output in ((56, '{"broken":\n000'), (18, '{"broken":\n200')):
            with self.subTest(curl_exit=code, output=output):
                self.assert_result(
                    [event(code, output), event(0, '{"ok":true}\n200')],
                    (0, '{"ok":true}\n200\n', 2),
                )

    def test_get_transport_budget_is_bounded(self):
        cases = (
            [event(7, "\n000")],
            [event(7, "\n000"), event(28, "\n000"), event(56, "\n000")],
        )
        for events in cases:
            with self.subTest(events=events):
                self.assert_result(events, (1, "\n0\n", 3))

    def test_http_success_and_client_errors_are_not_retried(self):
        for status in (200, 201, 401, 404):
            with self.subTest(status=status):
                output = f'{{"status":{status}}}\n{status}'
                self.assert_result([event(0, output)], (0, output + "\n", 1))

    def test_existing_http_server_retry_is_preserved(self):
        self.assert_result(
            [event(0, "unavailable\n503"), event(0, "busy\n502"), event(0, "ok\n200")],
            (0, "ok\n200\n", 3),
        )
        self.assert_result([event(0, "unavailable\n503")], (0, "unavailable\n503\n", 3))

    def test_post_transport_errors_are_not_replayed(self):
        for code, output in ((7, "\n000"), (56, '{"partial":\n000')):
            with self.subTest(curl_exit=code):
                self.assert_result([event(code, output)], (0, output + "\n", 1), "POST")

    def test_real_curl_retries_empty_loopback_replies(self):
        self.assertIsNotNone(shutil.which("curl"), "This regression needs real curl")
        server = HTTPServer(("127.0.0.1", 0), FlakyHandler)
        server.request_count = 0
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/read"
            result = run_helper(None, url=url)
            self.assertEqual(result, (0, '{"ok":true}\n200\n', None, False))
            self.assertEqual(server.request_count, 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
