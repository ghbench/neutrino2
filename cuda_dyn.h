#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// Minimal dynamic loader for CUDA Driver API (nvcuda.dll / libcuda.so.1)
// and NVRTC (nvrtc64_*.dll / libnvrtc.so) with zero compile-time CUDA SDK/MSVC deps.

namespace cuda_dyn {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUgraph = void*;
using CUgraphExec = void*;
using CUdeviceptr = uint64_t;
using nvrtcResult = int;
using nvrtcProgram = void*;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_JIT_INFO_LOG_BUFFER = 3;
constexpr int CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5;
constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct Api {
#ifdef _WIN32
    HMODULE h_cuda = nullptr;
    HMODULE h_nvrtc = nullptr;
    static void* sym(HMODULE m, const char* n) { return reinterpret_cast<void*>(GetProcAddress(m, n)); }
#else
    void* h_cuda = nullptr;
    void* h_nvrtc = nullptr;
    static void* sym(void* m, const char* n) { return dlsym(m, n); }
#endif

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceComputeCapability)(int*, int*, CUdevice) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    const char* (*nvrtcGetErrorString)(nvrtcResult) = nullptr;

    bool load() {
#ifdef _WIN32
        h_cuda = LoadLibraryA("nvcuda.dll");
        if (!h_cuda) return false;
        const char* nvrtc_names[] = {
            "nvrtc64_120_0.dll", "nvrtc64_124_0.dll", "nvrtc64_125_0.dll",
            "nvrtc64_126_0.dll", "nvrtc64_128_0.dll", "nvrtc64_112_0.dll"
        };
        for (const char* nm : nvrtc_names) {
            h_nvrtc = LoadLibraryA(nm);
            if (h_nvrtc) break;
        }
        if (!h_nvrtc) {
            const char* cp = std::getenv("CUDA_PATH");
            std::vector<std::string> dirs;
            if (cp && *cp) dirs.push_back(std::string(cp) + "\\bin");
            const char* vers[] = {"v12.8", "v12.6", "v12.5", "v12.4", "v12.3", "v12.2", "v12.1", "v12.0", "v11.8"};
            for (const char* v : vers) dirs.push_back(std::string("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\") + v + "\\bin");
            for (const auto& d : dirs) {
                for (const char* nm : nvrtc_names) {
                    h_nvrtc = LoadLibraryA((d + "\\" + nm).c_str());
                    if (h_nvrtc) break;
                }
                if (h_nvrtc) break;
            }
        }
#else
        h_cuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!h_cuda) return false;
        h_nvrtc = dlopen("libnvrtc.so", RTLD_LAZY);
        if (!h_nvrtc) h_nvrtc = dlopen("libnvrtc.so.12", RTLD_LAZY);
#endif

#define LOAD_CU(var, name) var = reinterpret_cast<decltype(var)>(sym(h_cuda, name)); if (!var) return false
#define LOAD_NV(var, name) var = reinterpret_cast<decltype(var)>(sym(h_nvrtc, name)); if (!var) return false
        LOAD_CU(cuInit, "cuInit");
        LOAD_CU(cuDeviceGetCount, "cuDeviceGetCount");
        LOAD_CU(cuDeviceGet, "cuDeviceGet");
        LOAD_CU(cuDeviceGetName, "cuDeviceGetName");
        LOAD_CU(cuDeviceComputeCapability, "cuDeviceComputeCapability");
        LOAD_CU(cuCtxCreate, "cuCtxCreate_v2");
        LOAD_CU(cuCtxDestroy, "cuCtxDestroy_v2");
        LOAD_CU(cuMemAlloc, "cuMemAlloc_v2");
        LOAD_CU(cuMemFree, "cuMemFree_v2");
        LOAD_CU(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        LOAD_CU(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        LOAD_CU(cuMemcpyDtoD, "cuMemcpyDtoD_v2");
        LOAD_CU(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
        LOAD_CU(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
        LOAD_CU(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
        LOAD_CU(cuMemsetD8, "cuMemsetD8_v2");
        LOAD_CU(cuMemsetD8Async, "cuMemsetD8Async");
        LOAD_CU(cuMemGetInfo, "cuMemGetInfo_v2");
        LOAD_CU(cuStreamCreate, "cuStreamCreate");
        LOAD_CU(cuStreamSynchronize, "cuStreamSynchronize");
        LOAD_CU(cuModuleLoadDataEx, "cuModuleLoadDataEx");
        LOAD_CU(cuModuleGetFunction, "cuModuleGetFunction");
        LOAD_CU(cuLaunchKernel, "cuLaunchKernel");
        LOAD_CU(cuGetErrorString, "cuGetErrorString");
        cuModuleUnload = reinterpret_cast<decltype(cuModuleUnload)>(sym(h_cuda, "cuModuleUnload"));
        cuStreamDestroy = reinterpret_cast<decltype(cuStreamDestroy)>(sym(h_cuda, "cuStreamDestroy_v2"));
        cuStreamBeginCapture = reinterpret_cast<decltype(cuStreamBeginCapture)>(sym(h_cuda, "cuStreamBeginCapture"));
        cuStreamEndCapture = reinterpret_cast<decltype(cuStreamEndCapture)>(sym(h_cuda, "cuStreamEndCapture"));
        cuGraphInstantiateWithFlags = reinterpret_cast<decltype(cuGraphInstantiateWithFlags)>(sym(h_cuda, "cuGraphInstantiateWithFlags"));
        cuGraphLaunch = reinterpret_cast<decltype(cuGraphLaunch)>(sym(h_cuda, "cuGraphLaunch"));
        cuGraphDestroy = reinterpret_cast<decltype(cuGraphDestroy)>(sym(h_cuda, "cuGraphDestroy"));
        cuGraphExecDestroy = reinterpret_cast<decltype(cuGraphExecDestroy)>(sym(h_cuda, "cuGraphExecDestroy"));

        if (h_nvrtc) {
            LOAD_NV(nvrtcCreateProgram, "nvrtcCreateProgram");
            LOAD_NV(nvrtcDestroyProgram, "nvrtcDestroyProgram");
            LOAD_NV(nvrtcCompileProgram, "nvrtcCompileProgram");
            LOAD_NV(nvrtcGetPTXSize, "nvrtcGetPTXSize");
            LOAD_NV(nvrtcGetPTX, "nvrtcGetPTX");
            LOAD_NV(nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
            LOAD_NV(nvrtcGetProgramLog, "nvrtcGetProgramLog");
            LOAD_NV(nvrtcGetErrorString, "nvrtcGetErrorString");
        }
#undef LOAD_CU
#undef LOAD_NV
        return true;
    }
};

struct CudaCtx {
    Api api;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod = nullptr;
    std::string dev_name;
    int cc_major = 0, cc_minor = 0;
    std::unordered_map<std::string, CUfunction> fns;
    std::vector<CUdeviceptr> owned_allocs;

    void check(CUresult rc, const char* what) const {
        if (rc != CUDA_SUCCESS) {
            const char* es = nullptr;
            api.cuGetErrorString(rc, &es);
            std::fprintf(stderr, "[CUDA FATAL] %s: err=%d (%s)\n", what, rc, es ? es : "unknown");
            std::exit(1);
        }
    }

    void release() {
        for (CUdeviceptr p : owned_allocs) {
            if (p && api.cuMemFree) api.cuMemFree(p);
        }
        owned_allocs.clear();
        fns.clear();
        if (mod && api.cuModuleUnload) { api.cuModuleUnload(mod); mod = nullptr; }
        if (stream && api.cuStreamDestroy) { api.cuStreamDestroy(stream); stream = nullptr; }
        if (ctx && api.cuCtxDestroy) { api.cuCtxDestroy(ctx); ctx = nullptr; }
    }

    bool init(int dev_idx = 0) {
        if (!api.load()) {
            std::fprintf(stderr, "Failed to load nvcuda / nvrtc DLLs.\n");
            return false;
        }
        auto fail = [&](const char* what, CUresult rc) {
            const char* es = nullptr;
            if (api.cuGetErrorString) api.cuGetErrorString(rc, &es);
            std::fprintf(stderr, "[CUDA INIT] %s failed: err=%d (%s)\n", what, rc, es ? es : "unknown");
            release();
            return false;
        };
        CUresult rc = api.cuInit(0);
        if (rc != CUDA_SUCCESS) return fail("cuInit", rc);
        int cnt = 0;
        rc = api.cuDeviceGetCount(&cnt);
        if (rc != CUDA_SUCCESS) return fail("cuDeviceGetCount", rc);
        if (cnt <= 0 || dev_idx >= cnt) {
            std::fprintf(stderr, "[CUDA INIT] No CUDA device %d (count=%d)\n", dev_idx, cnt);
            release();
            return false;
        }
        rc = api.cuDeviceGet(&dev, dev_idx);
        if (rc != CUDA_SUCCESS) return fail("cuDeviceGet", rc);
        char name_buf[256] = {};
        rc = api.cuDeviceGetName(name_buf, sizeof(name_buf), dev);
        if (rc != CUDA_SUCCESS) return fail("cuDeviceGetName", rc);
        dev_name = name_buf;
        rc = api.cuDeviceComputeCapability(&cc_major, &cc_minor, dev);
        if (rc != CUDA_SUCCESS) return fail("cuDeviceComputeCapability", rc);
        rc = api.cuCtxCreate(&ctx, 0, dev);
        if (rc != CUDA_SUCCESS) return fail("cuCtxCreate", rc);
        rc = api.cuStreamCreate(&stream, 0);
        if (rc != CUDA_SUCCESS) return fail("cuStreamCreate", rc);
        return true;
    }

    ~CudaCtx() {
        release();
    }

    std::pair<size_t, size_t> mem_info() const {
        size_t free_b = 0, tot_b = 0;
        api.cuMemGetInfo(&free_b, &tot_b);
        return {free_b, tot_b};
    }

    bool try_alloc(CUdeviceptr& out, size_t nbytes, bool zero = false) {
        out = 0;
        CUdeviceptr p = 0;
        CUresult rc = api.cuMemAlloc(&p, nbytes ? nbytes : 16);
        if (rc != CUDA_SUCCESS) {
            const char* es = nullptr;
            if (api.cuGetErrorString) api.cuGetErrorString(rc, &es);
            std::fprintf(stderr, "[CUDA ALLOC] cuMemAlloc(%zu bytes) failed: err=%d (%s)\n",
                nbytes, rc, es ? es : "unknown");
            return false;
        }
        owned_allocs.push_back(p);
        if (zero && nbytes) {
            rc = api.cuMemsetD8(p, 0, nbytes);
            if (rc != CUDA_SUCCESS) {
                const char* es = nullptr;
                if (api.cuGetErrorString) api.cuGetErrorString(rc, &es);
                std::fprintf(stderr, "[CUDA ALLOC] cuMemsetD8(%zu bytes) failed: err=%d (%s)\n",
                    nbytes, rc, es ? es : "unknown");
                return false;
            }
        }
        out = p;
        return true;
    }

    bool try_upload(CUdeviceptr& out, const void* src, size_t nbytes) {
        if (!try_alloc(out, nbytes, false)) return false;
        if (nbytes) {
            CUresult rc = api.cuMemcpyHtoD(out, src, nbytes);
            if (rc != CUDA_SUCCESS) {
                const char* es = nullptr;
                if (api.cuGetErrorString) api.cuGetErrorString(rc, &es);
                std::fprintf(stderr, "[CUDA UPLOAD] cuMemcpyHtoD(%zu bytes) failed: err=%d (%s)\n",
                    nbytes, rc, es ? es : "unknown");
                return false;
            }
        }
        return true;
    }

    CUdeviceptr alloc(size_t nbytes, bool zero = false) {
        CUdeviceptr p = 0;
        check(api.cuMemAlloc(&p, nbytes ? nbytes : 16), "cuMemAlloc");
        owned_allocs.push_back(p);
        if (zero && nbytes) check(api.cuMemsetD8(p, 0, nbytes), "cuMemsetD8");
        return p;
    }

    void h2d(CUdeviceptr dst, const void* src, size_t nbytes) const {
        if (nbytes) check(api.cuMemcpyHtoD(dst, src, nbytes), "cuMemcpyHtoD");
    }
    void h2d_async(CUdeviceptr dst, const void* src, size_t nbytes) const {
        if (nbytes) check(api.cuMemcpyHtoDAsync(dst, src, nbytes, stream), "cuMemcpyHtoDAsync");
    }
    void d2h(void* dst, CUdeviceptr src, size_t nbytes) const {
        if (nbytes) check(api.cuMemcpyDtoH(dst, src, nbytes), "cuMemcpyDtoH");
    }
    void d2h_async(void* dst, CUdeviceptr src, size_t nbytes) const {
        if (nbytes) check(api.cuMemcpyDtoHAsync(dst, src, nbytes, stream), "cuMemcpyDtoHAsync");
    }
    void d2d_async(CUdeviceptr dst, CUdeviceptr src, size_t nbytes) const {
        if (nbytes) check(api.cuMemcpyDtoDAsync(dst, src, nbytes, stream), "cuMemcpyDtoDAsync");
    }
    void zero_async(CUdeviceptr dst, size_t nbytes) const {
        if (nbytes) check(api.cuMemsetD8Async(dst, 0, nbytes, stream), "cuMemsetD8Async");
    }
    void sync() const { check(api.cuStreamSynchronize(stream), "cuStreamSynchronize"); }

    CUdeviceptr upload(const void* src, size_t nbytes) {
        CUdeviceptr p = alloc(nbytes, false);
        h2d(p, src, nbytes);
        return p;
    }

    bool load_ptx(const char* ptx) {
        char err_log[8192] = {};
        int jit_opts[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        void* jit_vals[] = { err_log, reinterpret_cast<void*>(sizeof(err_log)) };
        CUresult rc = api.cuModuleLoadDataEx(&mod, ptx, 2, jit_opts, jit_vals);
        if (rc != CUDA_SUCCESS) {
            std::fprintf(stderr, "[CU PTX JIT ERROR %d] %s\n", rc, err_log);
            return false;
        }
        return true;
    }

    bool compile_and_load(const char* src, const char* prog_name = "kernels.cu") {
        if (!api.h_nvrtc) {
            std::fprintf(stderr, "NVRTC DLL not available for runtime fallback.\n");
            return false;
        }
        nvrtcProgram prog = nullptr;
        nvrtcResult nr = api.nvrtcCreateProgram(&prog, src, prog_name, 0, nullptr, nullptr);
        if (nr != 0) {
            std::fprintf(stderr, "nvrtcCreateProgram failed: %s\n", api.nvrtcGetErrorString(nr));
            return false;
        }
        char arch_opt[64];
        std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", cc_major, cc_minor);
        const char* opts[] = { arch_opt, "--use_fast_math" };
        nr = api.nvrtcCompileProgram(prog, 2, opts);
        size_t log_sz = 0;
        api.nvrtcGetProgramLogSize(prog, &log_sz);
        if (log_sz > 1) {
            std::string log_str(log_sz, '\0');
            api.nvrtcGetProgramLog(prog, &log_str[0]);
            if (nr != 0) std::fprintf(stderr, "[NVRTC LOG]\n%s\n", log_str.c_str());
        }
        if (nr != 0) {
            api.nvrtcDestroyProgram(&prog);
            return false;
        }
        size_t ptx_sz = 0;
        api.nvrtcGetPTXSize(prog, &ptx_sz);
        std::string ptx(ptx_sz, '\0');
        api.nvrtcGetPTX(prog, &ptx[0]);
        api.nvrtcDestroyProgram(&prog);

        char err_log[8192] = {};
        int jit_opts[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        void* jit_vals[] = { err_log, reinterpret_cast<void*>(sizeof(err_log)) };
        CUresult rc = api.cuModuleLoadDataEx(&mod, ptx.c_str(), 2, jit_opts, jit_vals);
        if (rc != CUDA_SUCCESS) {
            std::fprintf(stderr, "[CU JIT ERROR %d] %s\n", rc, err_log);
            return false;
        }
        return true;
    }

    CUfunction fn(const char* name) {
        auto it = fns.find(name);
        if (it != fns.end()) return it->second;
        CUfunction f = nullptr;
        check(api.cuModuleGetFunction(&f, mod, name), name);
        fns[name] = f;
        return f;
    }

    void launch(const char* name, unsigned gx, unsigned gy, unsigned gz,
                unsigned bx, unsigned by, unsigned bz, size_t shmem, void** params) {
        check(api.cuLaunchKernel(fn(name), gx, gy, gz, bx, by, bz, static_cast<unsigned>(shmem), stream, params, nullptr), name);
    }
};

} // namespace cuda_dyn
