#pragma once
// Safetensors files: an 8-byte little-endian header length, a JSON header, then
// raw little-endian tensor data. The format cannot carry executable content.
// Files are memory-mapped where the platform allows it, so opening a large
// model is instant and only the tensors that are read get paged in.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tinytorch/dtype.h"
#include "tinytorch/tensor.h"

namespace tt {

class SafeTensors {
public:
    struct Entry {
        DType dtype;
        Shape shape;
        const std::byte* data;  // valid while this object lives; not necessarily aligned
        size_t nbytes;
    };

    // Validates the whole header before returning: ranges in bounds, sizes that
    // match shape and dtype, no overlaps and no gaps.
    explicit SafeTensors(const std::string& path);

    bool contains(const std::string& name) const { return entries_.count(name) != 0; }
    const Entry& entry(const std::string& name) const;
    const std::map<std::string, Entry>& entries() const { return entries_; }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    // Copies a tensor out, converting any numeric dtype to float.
    Tensor tensor(const std::string& name) const;

private:
    std::shared_ptr<const void> file_;  // mapping or buffer
    std::map<std::string, Entry> entries_;
    std::map<std::string, std::string> metadata_;
};

// Writes float tensors as F32, F16 or BF16 (names must be unique). The file is
// written under a temporary name and renamed, so a crash cannot truncate an
// existing checkpoint.
void save_safetensors(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors,
                      const std::map<std::string, std::string>& metadata = {}, DType dtype = DType::F32);

}  // namespace tt
