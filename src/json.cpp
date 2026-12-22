#include "json.h"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>

#include "tinytorch/error.h"

namespace tt::json {

Value::Value() = default;
Value::~Value() = default;
Value::Value(const Value&) = default;
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(const Value&) = default;
Value& Value::operator=(Value&&) noexcept = default;

const Value* Value::find(std::string_view key) const {
    for (auto& [k, v] : object)
        if (k == key) return &v;
    return nullptr;
}
const Value& Value::at(std::string_view key) const {
    const Value* v = find(key);
    TT_CHECK(v, "json: missing key \"", key, "\"");
    return *v;
}
int64_t Value::as_int() const {
    TT_CHECK(kind == Number && std::abs(number) <= 9007199254740992.0 && number == std::floor(number), "json: expected an integer");
    return int64_t(number);
}
double Value::as_double() const {
    TT_CHECK(kind == Number, "json: expected a number");
    return number;
}
const std::string& Value::as_string() const {
    TT_CHECK(kind == String, "json: expected a string");
    return string;
}
int64_t Value::get_int(std::string_view key, int64_t def) const {
    const Value* v = find(key);
    return v && v->kind != Null ? v->as_int() : def;
}
double Value::get_double(std::string_view key, double def) const {
    const Value* v = find(key);
    return v && v->kind != Null ? v->as_double() : def;
}
bool Value::get_bool(std::string_view key, bool def) const {
    const Value* v = find(key);
    if (!v || v->kind == Null) return def;
    TT_CHECK(v->kind == Bool, "json: \"", key, "\" is not a boolean");
    return v->boolean;
}

namespace {

struct Parser {
    std::string_view s;
    size_t i = 0;

    [[noreturn]] void bad(const char* what) const { TT_CHECK(false, "json: ", what, " at byte ", i); std::abort(); }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    char peek() const { return i < s.size() ? s[i] : '\0'; }
    void expect(char c) {
        if (peek() != c) bad("unexpected character");
        ++i;
    }
    void word(std::string_view w) {
        if (s.substr(i, w.size()) != w) bad("unexpected token");
        i += w.size();
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) bad("truncated \\u escape");
        uint32_t v = 0;
        const auto r = std::from_chars(s.data() + i, s.data() + i + 4, v, 16);
        if (r.ptr != s.data() + i + 4) bad("bad \\u escape");
        i += 4;
        return v;
    }
    static void utf8(std::string& o, uint32_t c) {
        if (c < 0x80) o += char(c);
        else if (c < 0x800) o += char(0xc0 | (c >> 6)), o += char(0x80 | (c & 63));
        else if (c < 0x10000) o += char(0xe0 | (c >> 12)), o += char(0x80 | ((c >> 6) & 63)), o += char(0x80 | (c & 63));
        else o += char(0xf0 | (c >> 18)), o += char(0x80 | ((c >> 12) & 63)), o += char(0x80 | ((c >> 6) & 63)), o += char(0x80 | (c & 63));
    }
    std::string str() {
        expect('"');
        std::string o;
        for (;;) {
            if (i >= s.size()) bad("unterminated string");
            const char c = s[i++];
            if (c == '"') return o;
            if (static_cast<unsigned char>(c) < 0x20) bad("control character in string");
            if (c != '\\') {
                o += c;
                continue;
            }
            if (i >= s.size()) bad("unterminated string");
            switch (s[i++]) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t c1 = hex4();
                    if (c1 >= 0xd800 && c1 < 0xdc00) {
                        word("\\u");
                        const uint32_t c2 = hex4();
                        if (c2 < 0xdc00 || c2 > 0xdfff) bad("unpaired surrogate");
                        c1 = 0x10000 + ((c1 - 0xd800) << 10) + (c2 - 0xdc00);
                    } else if (c1 >= 0xdc00 && c1 < 0xe000) {
                        bad("unpaired surrogate");
                    }
                    utf8(o, c1);
                    break;
                }
                default: bad("bad escape");
            }
        }
    }
    Value value(int depth) {
        if (depth > 64) bad("nesting too deep");
        ws();
        Value v;
        switch (peek()) {
            case '{':
                v.kind = Value::Object;
                ++i;
                ws();
                if (peek() == '}') { ++i; return v; }
                for (;;) {
                    ws();
                    std::string k = str();
                    ws();
                    expect(':');
                    v.object.emplace_back(std::move(k), value(depth + 1));
                    ws();
                    if (peek() == ',') { ++i; continue; }
                    expect('}');
                    return v;
                }
            case '[':
                v.kind = Value::Array;
                ++i;
                ws();
                if (peek() == ']') { ++i; return v; }
                for (;;) {
                    v.array.push_back(value(depth + 1));
                    ws();
                    if (peek() == ',') { ++i; continue; }
                    expect(']');
                    return v;
                }
            case '"': v.kind = Value::String; v.string = str(); return v;
            case 't': word("true"); v.kind = Value::Bool; v.boolean = true; return v;
            case 'f': word("false"); v.kind = Value::Bool; return v;
            case 'n': word("null"); return v;
            default: {
                if (peek() != '-' && (peek() < '0' || peek() > '9')) bad("unexpected character");
                v.kind = Value::Number;
                const auto r = std::from_chars(s.data() + i, s.data() + s.size(), v.number);
                if (r.ec != std::errc()) bad("bad number");
                i = size_t(r.ptr - s.data());
                return v;
            }
        }
    }
};

}  // namespace

Value parse(std::string_view text) {
    Parser p{text};
    Value v = p.value(0);
    p.ws();
    if (p.i != text.size()) p.bad("trailing data");
    return v;
}

Value parse_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    TT_CHECK(f.good(), "cannot open ", path);
    const std::string text((std::istreambuf_iterator<char>(f)), {});
    return parse(text);
}

std::string quote(std::string_view s) {
    static const char* hex = "0123456789abcdef";
    std::string o = "\"";
    for (char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if (u < 0x20) o += "\\u00", o += hex[u >> 4], o += hex[u & 15];
        else o += c;
    }
    return o + '"';
}

}  // namespace tt::json
