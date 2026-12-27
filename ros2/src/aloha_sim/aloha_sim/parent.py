"""On Windows ros2 launch and ros2 run can only end the small .exe that started a node, not the node. So the node watches it."""
import ctypes
import os
import sys
import threading


def leave_with_parent():
    """End this process as soon as the one that started it is gone. Elsewhere than on Windows a signal does that."""
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype, kernel.WaitForSingleObject.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_uint32)
    parent = kernel.OpenProcess(0x00100000, False, os.getppid())    # only the right to wait for it
    if parent:
        threading.Thread(target=lambda: (kernel.WaitForSingleObject(parent, 0xFFFFFFFF), os._exit(0)), daemon=True).start()
