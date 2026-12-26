import sys

import act  # noqa: F401 - sets how MuJoCo draws, before anything imports it

sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # act.server speaks Chinese; a Windows console may not
