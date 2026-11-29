"""What a terminal sees when Ctrl-C cancels a salmon command's asynchronous prompt."""

import os
import signal
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal termination and stdin file descriptors")
def test_ctrl_c_at_the_spectrals_prompt_exits_quietly():
    # The same async prompt as the spectral viewer, without opening a browser or contacting a tracker.
    script = """
import asyncio
import os
import signal
import sys

from salmon import run
from salmon.common import commandgroup, prompt_async

@commandgroup.command()
async def probe():
    asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
    try:
        await prompt_async("Press enter", end=" ", flush=True)
    finally:
        print("Command cleaned up.")

# A pipe held open with no input leaves the prompt waiting for Ctrl-C.
read_end, write_end = os.pipe()
sys.stdin = os.fdopen(read_end)
signal.signal(signal.SIGINT, signal.default_int_handler)
run.show_release_notification = lambda: None
run.cleanup_tmp_dir = lambda: None
run.main()
"""
    result = subprocess.run([sys.executable, "-c", script, "probe"], capture_output=True, text=True, timeout=15)
    assert "Press enter" in result.stdout and "Command cleaned up." in result.stdout
    assert result.returncode == -signal.SIGINT
    assert result.stderr.strip() == "Interrupted."
