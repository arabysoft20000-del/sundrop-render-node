"""Batch Open Image Denoise: one device for many PNG frames (PIL I/O)."""
import ctypes as c
import os
import sys

import numpy as np
from PIL import Image

ptr, size, string = c.c_void_p, c.c_size_t, c.c_char_p


def main():
    lib_path, width, height, indir, outdir = sys.argv[1:6]
    width, height = int(width), int(height)
    lib = c.CDLL(lib_path)

    def bind(name, result, *args):
        return c.CFUNCTYPE(result, *args)((name, lib))

    lib.oidnNewDevice.restype = ptr
    dev = ptr(lib.oidnNewDevice(1))
    if not dev:
        sys.exit("no oidn device")
    num = bind("oidnSetDeviceInt", None, ptr, string, c.c_int)
    num(dev, b"numThreads", 4)
    error = bind("oidnGetDeviceError", c.c_int, ptr, ptr)
    bind("oidnCommitDevice", None, ptr)(dev)
    imag_fn = bind("oidnSetSharedFilterImage", None, ptr, string, ptr, c.c_int, size, size, size, size, size)
    set_bool = bind("oidnSetFilterBool", None, ptr, string, c.c_bool)
    commit_f = bind("oidnCommitFilter", None, ptr)
    exec_f = bind("oidnExecuteFilter", None, ptr)
    release_f = bind("oidnReleaseFilter", None, ptr)
    new_filter = bind("oidnNewFilter", ptr, ptr, string)

    os.makedirs(outdir, exist_ok=True)
    names = sorted(x for x in os.listdir(indir) if x.endswith(".png"))
    for name in names:
        src = os.path.join(indir, name)
        dst = os.path.join(outdir, name)
        if os.path.exists(dst):
            continue
        img = Image.open(src).convert("RGB")
        pixels = np.ascontiguousarray(np.asarray(img, dtype=np.float32) / 255.0)
        filt = new_filter(dev, b"RT")
        if not filt:
            sys.exit("no filter")
        for key in (b"color", b"output"):
            imag_fn(filt, key, pixels.ctypes.data, 3, width, height, 0, 0, 0)
        set_bool(filt, b"srgb", True)
        commit_f(filt)
        if error(dev, None):
            sys.exit("commit error")
        exec_f(filt)
        if error(dev, None):
            sys.exit("exec error")
        release_f(filt)
        out = (pixels.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(dst, compress_level=1)
        print("filtered", name, flush=True)
    lib.oidnReleaseDevice(dev)


if __name__ == "__main__":
    main()
