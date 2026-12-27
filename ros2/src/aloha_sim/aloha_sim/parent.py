"""On Windows ros2 launch and ros2 run can only end the small .exe that started a node, not the node. So the node watches it."""
import ctypes
import os
import sys
import threading


def leave_with_parent():
    """End this process as soon as the one that started it is gone. Elsewhere than on Windows a signal does that."""
    if sys.platform != "win32":
        return
    kernel, handle = ctypes.WinDLL("kernel32"), ctypes.c_void_p
    kernel.OpenProcess.restype = kernel.GetCurrentProcess.restype = handle
    kernel.WaitForSingleObject.argtypes, kernel.TerminateProcess.argtypes = (handle, ctypes.c_uint32), (handle, ctypes.c_uint32)
    parent = kernel.OpenProcess(0x00100000, False, os.getppid())    # only the right to wait for it

    def watch():
        kernel.WaitForSingleObject(parent, 0xFFFFFFFF)
        kernel.TerminateProcess(kernel.GetCurrentProcess(), 0)      # at once: an ordinary exit can hang in the threads of the network

    if parent:
        threading.Thread(target=watch, daemon=True).start()
