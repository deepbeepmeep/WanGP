// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// CPython 3.10+ stable ABI. Consume the arguments already supplied to the dispatch mode.
// No libtorch dependency, Python container per operation or tensor kept by the trace.
#define Py_LIMITED_API 0x030a0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstring>
#include <new>
#include <vector>
#include "graph_launch.h"

namespace {
struct Op {
    PyObject *func;
    Py_ssize_t positional;
    size_t end;
};

int same(PyObject *v, PyObject *w) {
    if (v == w) return 1;
    if (Py_TYPE(v) != Py_TYPE(w) || PyType_Check(v)) return 0;
    if (PyFloat_CheckExact(v)) {
        double d = PyFloat_AsDouble(v), e = PyFloat_AsDouble(w);
        return std::memcmp(&d, &e, sizeof(d)) == 0;
    }
    return PyObject_RichCompareBool(v, w, Py_EQ);
}

struct Trace {
    PyObject_HEAD
    PyObject *scalars;
    Trace *reference;
    size_t matched;
    std::vector<Op> ops;
    std::vector<PyObject *> values;

    void keep(PyObject *v) {
        values.push_back(v);
        Py_INCREF(v);
    }

    PyObject *arg(PyObject *v) const {
        if (PyLong_Check(v) || PyFloat_Check(v) || PyUnicode_Check(v)) return v;
        auto type = reinterpret_cast<PyObject *>(Py_TYPE(v));
        const auto n = PyTuple_Size(scalars);
        for (Py_ssize_t i = 0; i < n; ++i)
            if (type == PyTuple_GetItem(scalars, i)) return v;
        return type;
    }

    // Match in place. Allocate a new recording only at the first discrepancy:
    // its common prefix must then be preserved for the following layer.
    void detach() {
        auto r = reference;
        const size_t count = matched ? r->ops[matched-1].end : 0;
        ops.reserve(matched);
        values.reserve(count);
        for (size_t i = 0; i < matched; ++i) {
            ops.push_back(r->ops[i]);
            Py_INCREF(ops.back().func);
        }
        for (size_t i = 0; i < count; ++i) keep(r->values[i]);
        reference = nullptr;
        Py_DECREF(r);
    }

    int matches(PyObject *func, PyObject *args, PyObject *kwargs, Py_ssize_t count) const {
        const auto &r = *reference;
        if (matched >= r.ops.size()) return 0;
        const auto &op = r.ops[matched];
        size_t pos = matched ? r.ops[matched-1].end : 0;
        if (op.func != func || op.positional != count ||
            op.end != pos + count + (kwargs == Py_None ? 0 : 2 * PyDict_Size(kwargs))) return 0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            int ok = same(r.values[pos++], arg(PyTuple_GetItem(args, i)));
            if (ok != 1) return ok;
        }
        if (kwargs != Py_None) {
            Py_ssize_t index = 0;
            PyObject *key, *v;
            while (PyDict_Next(kwargs, &index, &key, &v)) {
                if (pos + 2 > op.end) return 0;
                int ok = same(r.values[pos++], key);
                if (ok != 1) return ok;
                ok = same(r.values[pos++], arg(v));
                if (ok != 1) return ok;
            }
        }
        return pos == op.end;
    }
};

PyObject *create(PyTypeObject *type, PyObject *args, PyObject *) {
    PyObject *scalars, *ref = Py_None;
    if (!PyArg_ParseTuple(args, "O!|O:Trace", &PyTuple_Type, &scalars, &ref)) return nullptr;
    auto t = reinterpret_cast<Trace *>(PyType_GenericAlloc(type, 0));
    if (!t) return nullptr;
    new (&t->ops) std::vector<Op>();
    new (&t->values) std::vector<PyObject *>();
    t->scalars = Py_NewRef(scalars);
    if (Py_TYPE(ref) == type && !reinterpret_cast<Trace *>(ref)->reference)
        t->reference = reinterpret_cast<Trace *>(Py_NewRef(ref));
    return reinterpret_cast<PyObject *>(t);
}

void destroy(Trace *t) {
    auto type = Py_TYPE(t);
    for (auto op : t->ops) Py_DECREF(op.func);
    for (auto v : t->values) Py_DECREF(v);
    t->ops.~vector();
    t->values.~vector();
    Py_XDECREF(t->reference);
    Py_DECREF(t->scalars);
    PyObject_Free(t);
    Py_DECREF(type);
}

Py_ssize_t length(Trace *t) { return static_cast<Py_ssize_t>(t->reference ? t->matched : t->ops.size()); }

PyObject *finish_trace(Trace *t, PyObject *) {
    if (t->reference) {
        if (t->matched == t->reference->ops.size()) return Py_NewRef(t->reference);
        try { t->detach(); }
        catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
    }
    return Py_NewRef(t);
}

PyObject *record(Trace *t, PyObject *const *a, Py_ssize_t n) {
    if (n != 3 || !PyTuple_Check(a[1]) || (a[2] != Py_None && !PyDict_Check(a[2]))) {
        PyErr_SetString(PyExc_TypeError, "record expects an operator, args tuple and kwargs dict or None");
        return nullptr;
    }
    try {
        const auto count = PyTuple_Size(a[1]);
        if (t->reference) {
            int ok = t->matches(a[0], a[1], a[2], count);
            if (ok < 0) return nullptr;
            if (ok) { ++t->matched; Py_RETURN_NONE; }
            t->detach();
        }
        for (Py_ssize_t i = 0; i < count; ++i) t->keep(t->arg(PyTuple_GetItem(a[1], i)));
        if (a[2] != Py_None) {
            Py_ssize_t pos = 0;
            PyObject *key, *v;
            while (PyDict_Next(a[2], &pos, &key, &v)) {
                t->keep(key);
                t->keep(t->arg(v));
            }
        }
        t->ops.push_back({a[0], count, t->values.size()});
        Py_INCREF(a[0]);
    } catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}

// A prefix, keyword reordering or a change of overload, type or scalar ends the match.
// Compare exact values, including the sign of a floating-point zero.
Py_ssize_t mismatch(Trace *a, Trace *b) {
    auto n = length(a), m = length(b);
    if (a->reference) a = a->reference;
    if (b->reference) b = b->reference;
    size_t pos = 0;
    Py_ssize_t i = 0;
    for (; i < n && i < m; ++i) {
        const Op &x = a->ops[i], &y = b->ops[i];
        if (x.func != y.func || x.positional != y.positional || x.end != y.end) return i;
        for (; pos < x.end; ++pos) {
            int equal = same(a->values[pos], b->values[pos]);
            if (equal < 0) return -2;
            if (!equal) return i;
        }
    }
    return n == m ? -1 : i;
}

PyObject *compare(Trace *a, PyObject *other, int op) {
    if (Py_TYPE(a) != Py_TYPE(other) || (op != Py_EQ && op != Py_NE)) Py_RETURN_NOTIMPLEMENTED;
    auto i = mismatch(a, reinterpret_cast<Trace *>(other));
    if (i == -2) return nullptr;
    return PyBool_FromLong((i == -1) == (op == Py_EQ));
}

PyObject *difference(Trace *a, PyObject *other) {
    if (Py_TYPE(a) != Py_TYPE(other)) Py_RETURN_NOTIMPLEMENTED;
    auto b = reinterpret_cast<Trace *>(other);
    auto i = mismatch(a, b);
    if (i == -2) return nullptr;
    if (i == -1) Py_RETURN_NONE;
    auto func = [i](Trace *t) { return i < length(t) ? (t->reference ? t->reference : t)->ops[i].func : Py_None; };
    return Py_BuildValue("(nOO)", i, func(a), func(b));
}

PyMethodDef methods[] = {
    {"finish", reinterpret_cast<PyCFunction>(finish_trace), METH_NOARGS, nullptr},
    {"record", reinterpret_cast<PyCFunction>(record), METH_FASTCALL, nullptr},
    {"difference", reinterpret_cast<PyCFunction>(difference), METH_O, nullptr},
    {nullptr}
};
PyType_Slot slots[] = {
    {Py_tp_new, reinterpret_cast<void *>(create)}, {Py_tp_dealloc, reinterpret_cast<void *>(destroy)},
    {Py_tp_richcompare, reinterpret_cast<void *>(compare)}, {Py_sq_length, reinterpret_cast<void *>(length)},
    {Py_tp_methods, methods}, {0, nullptr}
};
PyType_Spec spec = {"mmgp._graph_trace.Trace", sizeof(Trace), 0, Py_TPFLAGS_DEFAULT, slots};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_graph_trace", nullptr, -1, observers};
}

PyMODINIT_FUNC PyInit__graph_trace() {
    PyObject *m = PyModule_Create(&module);
    if (!m) return nullptr;
    auto cb = PyLong_FromVoidPtr(reinterpret_cast<void *>(observe));
    if (!cb || PyModule_AddObject(m, "callback", cb) < 0) {
        Py_XDECREF(cb);
        Py_DECREF(m);
        return nullptr;
    }
    PyObject *type = PyType_FromSpec(&spec);
    if (!type || PyModule_AddObject(m, "Trace", type) < 0) {
        Py_XDECREF(type);
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
