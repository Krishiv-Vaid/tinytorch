#pragma once
// Internal: a small strict JSON reader for model configs, vocabularies and
// safetensors headers. Bounded nesting; throws tt::Error on malformed input.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tt::json {

struct Value {
    // Defined in json.cpp, where Value is complete: a vector of pairs holding
    // the type being defined is not allowed to be instantiated earlier.
    Value();
    ~Value();
    Value(const Value&);
    Value(Value&&) noexcept;
    Value& operator=(const Value&);
    Value& operator=(Value&&) noexcept;

    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;  // in file order

    const Value* find(std::string_view key) const;       // nullptr if absent or not an object
    const Value& at(std::string_view key) const;         // throws if absent
    int64_t as_int() const;                              // throws unless an exactly representable integer
    double as_double() const;
    const std::string& as_string() const;
    // Optional fields with a default (null counts as absent).
    int64_t get_int(std::string_view key, int64_t def) const;
    double get_double(std::string_view key, double def) const;
    bool get_bool(std::string_view key, bool def) const;
};

Value parse(std::string_view text);
Value parse_file(const std::string& path);
std::string quote(std::string_view s);

}  // namespace tt::json
