# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import shutil
import subprocess
import unittest
from pathlib import Path

BASH = shutil.which("bash")
SOURCE = Path(__file__).with_name("submit_code.sh").read_text()


def extract(start_marker, end_marker):
    start = SOURCE.index(start_marker)
    end = SOURCE.index(end_marker, start)
    return SOURCE[start:end]


FORMAT_MEMBERS = extract("format_members_md() {", "build_coauthor_trailers() {")
BUILD_README = extract("build_readme_body() {", "write_temp_json() {")


class TestReadmeTeamSection(unittest.TestCase):
    def test_contact_starts_on_its_own_line(self):
        script = "\n".join(
            [
                FORMAT_MEMBERS,
                BUILD_README,
                'MEMBERS=("张三|zhangsan|zhangsan@example.com|负责人" '
                '"李四|lisi|lisi@example.com|成员")',
                "TEAM_SLUG=test-team",
                "SCHOOL_FULL=test-university",
                "OP_BASE_NAME=test_op",
                "CJ_PROB_TITLE=test-problem",
                "CONTACT_NAME=张三",
                "USER_EMAIL=zhangsan@example.com",
                "build_readme_body",
            ]
        )
        result = subprocess.run(
            [BASH, "-c", script], check=True, capture_output=True, text=True
        )
        output = result.stdout

        self.assertIn("  - 李四，成员\n- 联系人：张三\n", output)
        self.assertNotIn("成员- 联系人：", output)


if __name__ == "__main__":
    unittest.main()
