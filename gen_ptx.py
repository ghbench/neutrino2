import ctypes, glob, os, pathlib, sys


def load_nvrtc():
    if sys.platform == "win32":
        candidates = []
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            candidates.append(os.path.join(cuda_path, "bin"))
        default_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
        if default_bin not in candidates:
            candidates.append(default_bin)
        for cuda_bin in candidates:
            if os.path.isdir(cuda_bin):
                os.add_dll_directory(cuda_bin)
                preferred = os.path.join(cuda_bin, "nvrtc64_120_0.dll")
                if os.path.isfile(preferred):
                    return ctypes.CDLL(preferred)
                matches = sorted(glob.glob(os.path.join(cuda_bin, "nvrtc64_*.dll")), reverse=True)
                if matches:
                    return ctypes.CDLL(matches[0])
        return ctypes.CDLL("nvrtc64_120_0.dll")
    else:
        for name in ("libnvrtc.so", "libnvrtc.so.12"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        for sub in ("lib64", "lib"):
            for pat in ("libnvrtc.so*",):
                for p in sorted(glob.glob(os.path.join(cuda_home, sub, pat))):
                    try:
                        return ctypes.CDLL(p)
                    except OSError:
                        continue
        raise RuntimeError("Could not locate libnvrtc. Install the CUDA Toolkit or set CUDA_PATH.")


nvrtc = load_nvrtc()
root = pathlib.Path(__file__).resolve().parent
raw = (root / "neutrino2_cuda_kernels.cuh").read_text(encoding="utf-8")
s0 = raw.find('R"CU(')
s1 = raw.rfind(')CU";')
assert s0 != -1 and s1 > s0, 'Could not find R"CU(...)CU"; wrapper'
src = raw[s0 + 5:s1].encode("utf-8")


def compile_ptx(arch: str) -> str:
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"kernels.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"--use_fast_math")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    if rc != 0:
        lsz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
        buf = ctypes.create_string_buffer(lsz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(buf.value.decode())
    psz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
    ptx = ctypes.create_string_buffer(psz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.raw.rstrip(b"\x00").decode("utf-8")


out = ["#pragma once\n"]
for name, arch in [("SM61", "compute_61"), ("SM75", "compute_75"), ("SM86", "compute_86")]:
    p = compile_ptx(arch)
    out.append(f'static const char* NEUTRINO2_PTX_{name} = R"N2PTX(\n{p}\n)N2PTX";\n')
    print(f"{name}: {len(p)} bytes")

(root / "neutrino2_ptx.h").write_text("".join(out), encoding="utf-8")
