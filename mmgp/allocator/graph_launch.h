// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Diagnostic CUPTI driver callback. No Python or CUDA calls on the callback thread.
// 64-bit prefixes from cupti_callbacks.h, generated_cuda_meta.h and cuda.h. Do not
// dereference kernelParams: their sizes are unavailable safely inside a callback.
#include <cstdint>
#include <vector>

namespace {
struct CallbackData {
    unsigned site;
    const char *name;
    const void *params;
};
struct Config {
    unsigned dims[7];  // grid xyz, block xyz, dynamic shared bytes
    void *stream, *attrs;
    unsigned count;
};
struct Extended { const Config *config; void *func; };
struct Kernel {
    void *func;
    unsigned dims[7];
    void *stream;
};
struct Launch {
    void *func, *stream;
    unsigned dims[7], kind, attributes, reserved;
};
static_assert(sizeof(Launch) == 56 && sizeof(Kernel) == 48);

struct Observer {
    std::vector<Launch> launches;
    bool incomplete = false;
};
thread_local Observer *active = nullptr;

void observe(void *, unsigned domain, unsigned id, const CallbackData *data) noexcept {
    auto t = active;
    if (!t || domain != 1 || data->site != 0 || t->incomplete) return;
    if (!data->params || t->launches.size() >= 32768) {
        t->incomplete = true;
        return;
    }
    Launch k{};
    k.kind = id;
    if (id == 307 || id == 442) {  // cuLaunchKernel, cuLaunchKernel_ptsz
        auto p = static_cast<const Kernel *>(data->params);
        k.func = p->func;
        k.stream = p->stream;
        std::memcpy(k.dims, p->dims, sizeof(k.dims));
    } else if (id == 652 || id == 653) {  // cuLaunchKernelEx, cuLaunchKernelEx_ptsz
        auto p = static_cast<const Extended *>(data->params);
        if (!p->config) { t->incomplete = true; return; }
        k.func = p->func;
        k.stream = p->config->stream;
        k.attributes = p->config->count;
        std::memcpy(k.dims, p->config->dims, sizeof(k.dims));
    } else {
        t->incomplete = true;
        return;
    }
    try { t->launches.push_back(k); }
    catch (...) { t->incomplete = true; }
}

PyObject *begin(PyObject *, PyObject *) {
    if (active) {
        PyErr_SetString(PyExc_RuntimeError, "nested launch probe");
        return nullptr;
    }
    active = new (std::nothrow) Observer;
    if (!active) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

PyObject *finish(PyObject *, PyObject *) {
    Observer *t = active;
    active = nullptr;
    if (!t) Py_RETURN_NONE;
    auto &list = t->launches;
    auto result = t->incomplete ? Py_NewRef(Py_None) :
        PyBytes_FromStringAndSize(reinterpret_cast<const char *>(list.data()), list.size() * sizeof(Launch));
    delete t;
    return result;
}

PyMethodDef observers[] = {
    {"begin", begin, METH_NOARGS, nullptr}, {"finish", finish, METH_NOARGS, nullptr}, {nullptr}
};
}
