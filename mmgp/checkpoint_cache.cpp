// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Windows read-only checkpoint storage. No Python, CUDA or PyTorch ABI dependencies.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
constexpr DWORD sector = 4096;
constexpr DWORD maxDepth = 8;
constexpr uint64_t mask = sector - 1;
struct Request {
    HANDLE file;
    void *destination;       // start of the reserved, sector-aligned space
    uint64_t position;       // sector-aligned file offset
    uint64_t required;       // includes leading padding, excludes trailing padding
    uint64_t capacity;
};

struct Reader {
    OVERLAPPED operation[maxDepth]{};
    HANDLE files[maxDepth]{};
    DWORD required[maxDepth]{};
    ~Reader() {
        for (auto &item : operation)
            if (item.hEvent) CloseHandle(item.hEvent);
    }

    DWORD read(const Request *requests, size_t count, DWORD part, DWORD depth) {
        if (!requests || !depth || depth > maxDepth || !part || (part & mask))
            return ERROR_INVALID_PARAMETER;
        // Validate the entire batch before lending any destination to Windows.
        for (size_t j = 0; j < count; ++j) {
            auto &r = requests[j];
            if (!r.destination || (uintptr_t(r.destination) & mask) || (r.position & mask) ||
                r.position > INT64_MAX || !r.required || r.required > INT64_MAX - r.position ||
                ((r.required + mask) & ~mask) > r.capacity ||
                r.capacity > UINTPTR_MAX - uintptr_t(r.destination))
                return ERROR_INVALID_PARAMETER;
        }
        for (DWORD i = 0; i < depth; ++i) {
            if (!operation[i].hEvent) {
                operation[i].hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!operation[i].hEvent) return GetLastError();
            }
        }
        DWORD error = ERROR_SUCCESS;
        size_t head = 0, tail = 0;
        auto finish = [&]() {
            const size_t i = head++ % depth;
            DWORD got = 0;
            if (!GetOverlappedResult(files[i], &operation[i], &got, TRUE)) {
                if (!error) error = GetLastError();
            } else if (got < required[i] && !error) {
                error = ERROR_HANDLE_EOF;
            }
        };
        for (size_t j = 0; j < count && !error; ++j) {
            auto &r = requests[j];
            for (uint64_t offset = 0; offset < r.required; offset += part) {
                if (tail - head == depth) finish();
                if (error) break;
                const size_t i = tail % depth;
                auto &op = operation[i];
                HANDLE event = op.hEvent;
                op = {};
                op.hEvent = event;
                op.Offset = DWORD(r.position + offset);
                op.OffsetHigh = DWORD((r.position + offset) >> 32);
                required[i] = DWORD(std::min<uint64_t>(part, r.required - offset));
                const DWORD size = DWORD((required[i] + mask) & ~mask);
                auto dst = static_cast<uint8_t *>(r.destination) + offset;
                if (!ReadFile(r.file, dst, size, nullptr, &op)) {
                    DWORD code = GetLastError();
                    if (code != ERROR_IO_PENDING) {
                        error = code;
                        break;
                    }
                }
                files[i] = r.file;
                ++tail;
            }
        }
        // Even a failed batch cannot hand its slots back to a retry until every write has stopped.
        while (head < tail) finish();
        return error;
    }
};
thread_local Reader reader;
}

#define API extern "C" __declspec(dllexport) DWORD
API checkpoint_read(const Request *requests, size_t count, DWORD part, DWORD depth) {
    return reader.read(requests, count, part, depth);
}

API checkpoint_open(HANDLE original, HANDLE *result) {
    // Reopen the very same file that supplied the header, even if its path has since changed.
    HANDLE file = ReOpenFile(original, GENERIC_READ, FILE_SHARE_READ,
                             FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
    if (file == INVALID_HANDLE_VALUE) return GetLastError();
    *result = file;
    return ERROR_SUCCESS;
}

API checkpoint_view(HANDLE file, uint64_t position, uint64_t bytes, void **result) {
    if (!bytes || bytes > INT64_MAX || (position & mask)) return ERROR_INVALID_PARAMETER;
    const uint64_t capacity = (bytes + mask) & ~mask;
    void *p = VirtualAlloc(nullptr, capacity, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) return GetLastError();
    const Request request{file, p, position, bytes, capacity};
    DWORD error = reader.read(&request, 1, 64u << 20, 4);
    DWORD old;
    if (!error && !VirtualProtect(p, capacity, PAGE_READONLY, &old)) error = GetLastError();
    if (error) VirtualFree(p, 0, MEM_RELEASE);
    else *result = p;
    return error;
}

API checkpoint_free(void *p) {
    return VirtualFree(p, 0, MEM_RELEASE) ? ERROR_SUCCESS : GetLastError();
}

API checkpoint_close(HANDLE file) {
    return CloseHandle(file) ? ERROR_SUCCESS : GetLastError();
}
