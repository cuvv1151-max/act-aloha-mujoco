"""How a node ends on Windows.

ros2 launch and ros2 run can only end the small .exe that started a node, not the node, so the node watches it. And an
ordinary exit can hang there for ever, in the threads of the network or of the middleware, so the node ends itself at once.
"""
import ctypes
import os
import sys
import threading

WINDOWS = sys.platform == "win32"


def leave(code=0):
    """End this process."""
    if not WINDOWS:
        sys.exit(code)
    sys.stdout.flush()
    sys.stderr.flush()
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype, kernel.TerminateProcess.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_uint32)
    kernel.TerminateProcess(kernel.GetCurrentProcess(), code)


def leave_with_parent():
    """End this process as soon as the one that started it is gone. Elsewhere than on Windows a signal does that."""
    if not WINDOWS:
        return
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype, kernel.WaitForSingleObject.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_uint32)
    parent = kernel.OpenProcess(0x00100000, False, os.getppid())    # only the right to wait for it
    if parent:
        threading.Thread(target=lambda: (kernel.WaitForSingleObject(parent, 0xFFFFFFFF), leave()), daemon=True).start()
