#include "tinytorch/safetensors.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

#include "json.h"
#include "parallel.h"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define TT_MMAP 1
#endif

static_assert(std::endian::native == std::endian::little, "safetensors I/O assumes a little-endian machine");

namespace tt {

namespace {

std::pair<std::shared_ptr<const void>, size_t> map_file(const std::string& path) {
#if TT_MMAP
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    TT_CHECK(fd >= 0, "cannot open ", path);
    struct stat st {};
    const bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
    const size_t n = ok ? size_t(st.st_size) : 0;
    void* p = ok ? ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    ::close(fd);
    TT_CHECK(p != MAP_FAILED, "cannot map ", path);
    return {std::shared_ptr<const void>(p, [n](const void* q) { ::munmap(const_cast<void*>(q), n); }), n};
#else
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    TT_CHECK(f.good(), "cannot open ", path);
    const size_t n = size_t(f.tellg());
    auto buf = std::make_shared<std::vector<char>>(n);
    f.seekg(0);
    f.read(buf->data(), std::streamsize(n));
    TT_CHECK(f.good(), "cannot read ", path);
    return {std::shared_ptr<const void>(buf, buf->data()), n};
#endif
}

template <class S, class F>
void convert(const std::byte* src, float* dst, int64_t n, const F& f) {
    detail::parallel_for(0, n, 1 << 16, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            S v;
            std::memcpy(&v, src + size_t(i) * sizeof(S), sizeof(S));
            dst[i] = f(v);
        }
    });
}

}  // namespace

SafeTensors::SafeTensors(const std::string& path) {
    auto [file, size] = map_file(path);
    file_ = file;
    const auto* base = static_cast<const std::byte*>(file_.get());
    TT_CHECK(size >= 8, path, " is too short to be a safetensors file");
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    TT_CHECK(hlen <= size - 8 && hlen <= (uint64_t(100) << 20), path, ": header length ", hlen, " is out of range");
    const json::Value h = json::parse({reinterpret_cast<const char*>(base) + 8, size_t(hlen)});
    TT_CHECK(h.kind == json::Value::Object, path, ": header is not a JSON object");
    const uint64_t body = size - 8 - hlen;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (auto& [name, v] : h.object) {
        if (name == "__metadata__") {
            for (auto& [k, m] : v.object) metadata_[k] = m.as_string();
            continue;
        }
        Entry e{};
        TT_CHECK(parse_dtype(v.at("dtype").as_string(), e.dtype), path, ": tensor '", name, "' has unsupported dtype ",
                 v.at("dtype").as_string());
        for (auto& d : v.at("shape").array) e.shape.push_back(d.as_int());
        const auto& off = v.at("data_offsets").array;
        TT_CHECK(off.size() == 2, path, ": bad data_offsets for '", name, "'");
        const int64_t b = off[0].as_int(), en = off[1].as_int(), n = numel(e.shape);
        TT_CHECK(b >= 0 && b <= en && uint64_t(en) <= body, path, ": data of '", name, "' lies outside the file");
        TT_CHECK(uint64_t(en - b) / dtype_size(e.dtype) == uint64_t(n) && uint64_t(en - b) % dtype_size(e.dtype) == 0, path,
                 ": '", name, "' has ", en - b, " bytes for shape ", to_string(e.shape), " of ", dtype_name(e.dtype));
        e.data = base + 8 + hlen + b;
        e.nbytes = size_t(en - b);
        TT_CHECK(entries_.emplace(name, e).second, path, ": duplicate tensor '", name, "'");
        ranges.emplace_back(uint64_t(b), uint64_t(en));
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t at = 0;
    for (auto [b, e] : ranges) {
        TT_CHECK(b == at, path, ": tensor data overlaps or has gaps at byte ", at);
        at = e;
    }
    TT_CHECK(at == body, path, ": ", body - at, " bytes after the last tensor");
}

const SafeTensors::Entry& SafeTensors::entry(const std::string& name) const {
    auto it = entries_.find(name);
    TT_CHECK(it != entries_.end(), "safetensors: no tensor named '", name, "'");
    return it->second;
}

Tensor SafeTensors::tensor(const std::string& name) const {
    const Entry& e = entry(name);
    Tensor t = Tensor::empty(e.shape);
    const int64_t n = t.numel();
    float* d = t.data();
    auto cast = [](auto v) { return float(v); };
    switch (e.dtype) {
        case DType::F32: if (n) std::memcpy(d, e.data, e.nbytes); break;
        case DType::F64: convert<double>(e.data, d, n, cast); break;
        case DType::F16: convert<uint16_t>(e.data, d, n, half_to_float); break;
        case DType::BF16: convert<uint16_t>(e.data, d, n, bf16_to_float); break;
        case DType::I64: convert<int64_t>(e.data, d, n, cast); break;
        case DType::I32: convert<int32_t>(e.data, d, n, cast); break;
        case DType::I16: convert<int16_t>(e.data, d, n, cast); break;
        case DType::I8: convert<int8_t>(e.data, d, n, cast); break;
        case DType::U8:
        case DType::Bool: convert<uint8_t>(e.data, d, n, cast); break;
    }
    return t;
}

void save_safetensors(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors,
                      const std::map<std::string, std::string>& metadata, DType dtype) {
    TT_CHECK(dtype == DType::F32 || dtype == DType::F16 || dtype == DType::BF16, "save_safetensors: dtype must be F32, F16 or BF16");
    std::string h = "{";
    if (!metadata.empty()) {
        h += "\"__metadata__\":{";
        for (auto& [k, v] : metadata) h += (h.back() == '{' ? "" : ",") + json::quote(k) + ":" + json::quote(v);
        h += "}";
    }
    uint64_t at = 0;
    std::set<std::string> seen;
    for (auto& [name, t] : tensors) {
        TT_CHECK(name != "__metadata__" && seen.insert(name).second, "save_safetensors: invalid or repeated name '", name, "'");
        const uint64_t end = at + uint64_t(t.numel()) * dtype_size(dtype);
        std::string shape;
        for (int64_t s : t.shape()) shape += (shape.empty() ? "" : ",") + std::to_string(s);
        h += (h.back() == '{' ? "" : ",") + json::quote(name) + ":{\"dtype\":\"" + dtype_name(dtype) + "\",\"shape\":[" + shape +
             "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(end) + "]}";
        at = end;
    }
    h += "}";
    while (h.size() % 8) h += ' ';  // keeps tensor data 8-byte aligned

    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary);
        TT_CHECK(os.good(), "cannot open ", tmp, " for writing");
        const uint64_t hlen = h.size();
        os.write(reinterpret_cast<const char*>(&hlen), 8);
        os.write(h.data(), std::streamsize(h.size()));
        for (auto& [name, t] : tensors) {
            const Tensor c = t.detach().contiguous();
            if (dtype == DType::F32) {
                os.write(reinterpret_cast<const char*>(c.data()), std::streamsize(c.numel() * 4));
                continue;
            }
            std::vector<uint16_t> buf(size_t(c.numel()));
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = dtype == DType::F16 ? float_to_half(c.data()[i]) : float_to_bf16(c.data()[i]);
            os.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size() * 2));
        }
        os.flush();
        TT_CHECK(os.good(), "write to ", tmp, " failed");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    TT_CHECK(!ec, "cannot rename ", tmp, " to ", path, ": ", ec.message());
}

}  // namespace tt
