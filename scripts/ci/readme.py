"""Run the commands of a document as a person would copy them: every block marked as `bash`, in order."""

import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def commands(text: str) -> list[str]:
    found = re.findall(r"^```bash\n(.*?)\n```$", text, re.MULTILINE | re.DOTALL)
    if not found:
        raise ValueError("there is no command in the document")
    return found


def main(arguments: Sequence[str] | None = None) -> int:
    file = Path((sys.argv[1:] if arguments is None else arguments)[0]).resolve()
    script = "\n".join(commands(file.read_text(encoding="utf-8")))
    print(script, flush=True)
    done = subprocess.run(["bash", "-euxo", "pipefail", "-c", script], cwd=file.parent, check=False)  # noqa: S607
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
