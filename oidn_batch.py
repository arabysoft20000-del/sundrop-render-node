"""Batch Open Image Denoise: one device for many PNG frames."""
import ctypes as c
import os
import subprocess
import sys
import numpy as np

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
    num(dev, b"numThreads", 2)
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
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-frames:v", "1",
                              "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        planes = np.frombuffer(raw, dtype=np.float32).reshape(3, height, width)
        pixels = np.ascontiguousarray(planes[::-1].transpose(1, 2, 0))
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
        out = np.ascontiguousarray(pixels[::-1].transpose(2, 0, 1))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gbrpf32le",
                        "-s", f"{width}x{height}", "-i", "-", "-frames:v", "1",
                        "-pix_fmt", "rgb24", "-compression_level", "1", "-y", dst],
                       input=out.tobytes(), check=True)
        print("filtered", name, flush=True)
    lib.oidnReleaseDevice(dev)


if __name__ == "__main__":
    main()
