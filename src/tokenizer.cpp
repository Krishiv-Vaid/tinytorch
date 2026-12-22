#include "tinytorch/tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <queue>
#include <unordered_set>

#include "json.h"
#include "tinytorch/error.h"
#include "unicode_tables.h"

namespace tt {

namespace {

template <size_t N>
bool in_table(const unicode::Range (&t)[N], uint32_t c) {
    auto it = std::upper_bound(std::begin(t), std::end(t), c, [](uint32_t v, const unicode::Range& r) { return v < r.lo; });
    return it != std::begin(t) && c <= std::prev(it)->hi;
}

enum class Class { Letter, Number, Space, Other };

struct Char {
    Class cls;
    size_t len;
};

// Classifies the character at s[i]. A malformed sequence counts as one byte of Other.
Char char_at(std::string_view s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const uint32_t c0 = b(i);
    uint32_t c = c0;
    size_t len = 1;
    if (c0 >= 0x80) {
        const size_t need = c0 >= 0xf0 ? 4 : c0 >= 0xe0 ? 3 : 2;
        const uint32_t min = need == 4 ? 0x10000 : need == 3 ? 0x800 : 0x80;
        if (c0 < 0xc2 || c0 > 0xf4 || i + need > s.size()) return {Class::Other, 1};
        c = c0 & (0x7fu >> need);
        for (size_t k = 1; k < need; ++k) {
            if ((b(i + k) & 0xc0) != 0x80) return {Class::Other, 1};
            c = (c << 6) | (b(i + k) & 63);
        }
        if (c < min || c > 0x10ffff || (c >= 0xd800 && c < 0xe000)) return {Class::Other, 1};
        len = need;
    }
    if (in_table(unicode::kLetter, c)) return {Class::Letter, len};
    if (in_table(unicode::kNumber, c)) return {Class::Number, len};
    if (in_table(unicode::kSpace, c)) return {Class::Space, len};
    return {Class::Other, len};
}

// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void split_pattern(std::string_view s, std::vector<std::string_view>& out) {
    size_t i = 0;
    while (i < s.size()) {
        const size_t start = i;
        if (s[i] == '\'') {
            size_t n = 0;
            for (std::string_view c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
                if (s.substr(i, c.size()) == c) {
                    n = c.size();
                    break;
                }
            if (n) {
                out.push_back(s.substr(i, n));
                i += n;
                continue;
            }
        }
        Char c = char_at(s, i);
        size_t j = i;
        if (s[i] == ' ' && i + 1 < s.size()) {
            const Char next = char_at(s, i + 1);
            if (next.cls != Class::Space) {
                c = next;
                j = i + 1;
            }
        }
        const Class cls = c.cls;
        size_t last = j;  // start of the last character taken
        while (j < s.size() && (c = char_at(s, j)).cls == cls) {
            last = j;
            j += c.len;
        }
        // Whitespace before a word gives its last character back, so that " word"
        // keeps its space, unless that is all there is.
        if (cls == Class::Space && j < s.size() && last > start) j = last;
        out.push_back(s.substr(start, j - start));
        i = j;
    }
}

uint64_t pair_key(int32_t a, int32_t b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }

// GPT-2 writes vocabularies in printable characters: bytes that are not
// printable Latin-1 are shifted to U+0100 and up.
struct ByteMap {
    std::string enc[256];
    std::unordered_map<std::string, unsigned char> dec;
    ByteMap() {
        uint32_t next = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            const uint32_t c = keep ? b : next++;
            enc[b] = c < 0x80 ? std::string(1, char(c)) : std::string{char(0xc0 | (c >> 6)), char(0x80 | (c & 63))};
            dec[enc[b]] = static_cast<unsigned char>(b);
        }
    }
};
const ByteMap& byte_map() {
    static const ByteMap m;
    return m;
}
std::string to_printable(const std::string& bytes) {
    std::string o;
    for (char c : bytes) o += byte_map().enc[static_cast<unsigned char>(c)];
    return o;
}
bool from_printable(const std::string& s, std::string& out) {
    out.clear();
    for (size_t i = 0; i < s.size();) {
        const size_t n = static_cast<unsigned char>(s[i]) < 0x80 ? 1 : 2;
        auto it = byte_map().dec.find(s.substr(i, n));
        if (it == byte_map().dec.end()) return false;
        out += char(it->second);
        i += n;
    }
    return true;
}

}  // namespace

std::vector<std::string_view> detail::gpt2_split(std::string_view text, bool individual_digits) {
    std::vector<std::string_view> out;
    if (!individual_digits) {
        split_pattern(text, out);
        return out;
    }
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        const Char c = char_at(text, i);
        if (c.cls == Class::Number) {
            split_pattern(text.substr(start, i - start), out);
            out.push_back(text.substr(i, c.len));
            start = i + c.len;
        }
        i += c.len;
    }
    split_pattern(text.substr(start), out);
    return out;
}

void Tokenizer::add_token(int64_t id, std::string bytes) {
    if (int64_t(tokens_.size()) <= id) tokens_.resize(size_t(id) + 1);
    tokens_[size_t(id)] = std::move(bytes);
}

void Tokenizer::finish() {
    for (int b = 0; b < 256; ++b) {
        auto it = ids_.find(std::string(1, char(b)));
        byte_id_[b] = it == ids_.end() ? -1 : int32_t(it->second);
    }
    for (size_t r = 0; r < merges_.size(); ++r) {
        const auto [a, b] = merges_[r];
        auto it = ids_.find(tokens_[size_t(a)] + tokens_[size_t(b)]);
        TT_CHECK(it != ids_.end(), "tokenizer: merge ", r, " produces a string that is not in the vocabulary");
        merge_of_.try_emplace(pair_key(a, b), Merge{int32_t(r), int32_t(it->second)});
    }
}

bool Tokenizer::covers_all_bytes() const {
    return std::all_of(std::begin(byte_id_), std::end(byte_id_), [](int32_t i) { return i >= 0; });
}

int64_t Tokenizer::special_id(const std::string& s) const {
    auto it = special_.find(s);
    return it == special_.end() ? -1 : it->second;
}

std::string Tokenizer::token_bytes(int64_t id) const {
    TT_CHECK(id >= 0 && id < vocab_size(), "tokenizer: id ", id, " out of range");
    return tokens_[size_t(id)];
}

std::string Tokenizer::decode(const std::vector<int64_t>& ids) const {
    std::string o;
    for (int64_t id : ids) o += token_bytes(id);
    return o;
}

// Symbols form a linked list; a heap holds candidate merges by (rank, position).
// Entries go stale when a neighbour merges first and are skipped when popped:
// O(n log n) even for one very long word.
void Tokenizer::encode_piece(std::string_view piece, std::vector<int64_t>& out) const {
    struct Sym {
        int32_t id, prev, next;
    };
    std::vector<Sym> s;
    s.reserve(piece.size());
    for (char c : piece)
        if (const int32_t id = byte_id_[static_cast<unsigned char>(c)]; id >= 0) s.push_back({id, int32_t(s.size()) - 1, int32_t(s.size()) + 1});
    if (s.empty()) return;
    s.back().next = -1;
    const auto n = int32_t(s.size());
    struct Cand {
        int32_t rank, pos, left, right, id;
        bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<>> heap;
    auto offer = [&](int32_t i) {
        if (i < 0 || s[size_t(i)].next < 0) return;
        const int32_t a = s[size_t(i)].id, b = s[size_t(s[size_t(i)].next)].id;
        if (auto it = merge_of_.find(pair_key(a, b)); it != merge_of_.end()) heap.push({it->second.rank, i, a, b, it->second.id});
    };
    for (int32_t i = 0; i < n; ++i) offer(i);
    while (!heap.empty()) {
        const Cand c = heap.top();
        heap.pop();
        Sym& l = s[size_t(c.pos)];
        if (l.id != c.left || l.next < 0 || s[size_t(l.next)].id != c.right) continue;
        Sym& r = s[size_t(l.next)];
        l.id = c.id;
        l.next = r.next;
        r.id = -1;
        if (l.next >= 0) s[size_t(l.next)].prev = c.pos;
        offer(l.prev);
        offer(c.pos);
    }
    for (int32_t i = 0; i >= 0; i = s[size_t(i)].next) out.push_back(s[size_t(i)].id);
}

void Tokenizer::encode_text(std::string_view text, std::vector<int64_t>& out) const {
    for (auto p : detail::gpt2_split(text, individual_digits_)) encode_piece(p, out);
}

std::vector<int64_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int64_t> out;
    while (parse_special && !special_.empty()) {
        size_t at = std::string_view::npos, len = 0;
        int64_t id = 0;
        for (auto& [s, i] : special_) {  // earliest match, longest on ties
            const size_t p = text.find(s);
            if (p != std::string_view::npos && (at == std::string_view::npos || p < at || (p == at && s.size() > len)))
                at = p, len = s.size(), id = i;
        }
        if (at == std::string_view::npos) break;
        encode_text(text.substr(0, at), out);
        out.push_back(id);
        text.remove_prefix(at + len);
    }
    encode_text(text, out);
    return out;
}

Tokenizer Tokenizer::train(std::string_view text, int64_t vocab_size, const std::vector<std::string>& special) {
    TT_CHECK(vocab_size >= 256 + int64_t(special.size()), "tokenizer: vocab_size must be at least 256 plus the special tokens");
    Tokenizer t;
    for (int b = 0; b < 256; ++b) {
        t.ids_[std::string(1, char(b))] = b;
        t.add_token(b, std::string(1, char(b)));
    }
    std::map<std::string_view, int64_t> counts;  // ordered: training is deterministic
    for (auto p : detail::gpt2_split(text, false)) ++counts[p];
    struct Word {
        std::vector<int32_t> ids;
        int64_t n;
    };
    std::vector<Word> words;
    for (auto& [w, n] : counts) {
        Word x{{}, n};
        for (char c : w) x.ids.push_back(static_cast<unsigned char>(c));
        words.push_back(std::move(x));
    }
    std::unordered_map<uint64_t, int64_t> freq;
    std::unordered_map<uint64_t, std::unordered_set<size_t>> where;
    auto count_word = [&](size_t w, int64_t sign) {
        const auto& ids = words[w].ids;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const uint64_t k = pair_key(ids[i], ids[i + 1]);
            freq[k] += sign * words[w].n;
            if (sign > 0) where[k].insert(w);
        }
    };
    for (size_t w = 0; w < words.size(); ++w) count_word(w, 1);
    while (t.vocab_size() + int64_t(special.size()) < vocab_size) {
        uint64_t best = 0;
        int64_t n = 1;
        for (auto& [k, c] : freq)
            if (c > n || (c == n && n > 1 && k < best)) best = k, n = c;
        if (n < 2) break;
        const auto a = int32_t(best >> 32), b = int32_t(best & 0xffffffffu);
        std::string bytes = t.tokens_[size_t(a)] + t.tokens_[size_t(b)];
        // Two merge orders can spell the same string; they share one id.
        const auto [it, fresh] = t.ids_.try_emplace(bytes, t.vocab_size());
        const auto id = int32_t(it->second);
        if (fresh) t.add_token(id, bytes);
        t.merges_.emplace_back(a, b);
        const auto affected = std::move(where[best]);
        for (size_t w : affected) {
            count_word(w, -1);
            auto& ids = words[w].ids;
            size_t o = 0;
            for (size_t i = 0; i < ids.size(); ++o)
                if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) ids[o] = id, i += 2;
                else ids[o] = ids[i++];
            ids.resize(o);
            count_word(w, 1);
        }
        freq.erase(best);
        where.erase(best);
    }
    for (auto& s : special) {
        const int64_t id = t.vocab_size();
        TT_CHECK(!s.empty() && t.special_.emplace(s, id).second, "tokenizer: empty or repeated special token");
        t.add_token(id, s);
    }
    t.finish();
    return t;
}

Tokenizer Tokenizer::load(const std::string& dir) {
    Tokenizer t;
    const std::filesystem::path d(dir);
    std::vector<std::pair<int64_t, std::string>> pending;
    const json::Value vocab = json::parse_file((d / "vocab.json").string());
    std::string bytes;
    for (auto& [k, v] : vocab.object) {
        const int64_t id = v.as_int();
        TT_CHECK(id >= 0 && id < (int64_t(1) << 24), "tokenizer: id ", id, " out of range");
        // GPT-2 lists <|endoftext|> in the vocabulary itself.
        if (k.size() > 4 && k.starts_with("<|") && k.ends_with("|>")) {
            t.special_[k] = id;
            t.add_token(id, k);
            continue;
        }
        TT_CHECK(from_printable(k, bytes), "tokenizer: vocabulary entry '", k, "' is not byte-level");
        t.ids_[bytes] = id;
        t.add_token(id, bytes);
    }
    if (std::filesystem::exists(d / "tokenizer.json")) {
        const json::Value j = json::parse_file((d / "tokenizer.json").string());
        if (auto* added = j.find("added_tokens"))
            for (auto& a : added->array) {
                const std::string& s = a.at("content").as_string();
                const int64_t id = a.at("id").as_int();
                TT_CHECK(id >= 0 && id < (int64_t(1) << 24), "tokenizer: id ", id, " out of range");
                t.special_[s] = id;
                t.add_token(id, s);
            }
        if (auto* pre = j.find("pre_tokenizer"))
            if (auto* seq = pre->find("pretokenizers"))
                for (auto& p : seq->array)
                    if (p.at("type").as_string() == "Digits" && p.get_bool("individual_digits", false)) t.individual_digits_ = true;
    }
    std::ifstream m(d / "merges.txt", std::ios::binary);
    TT_CHECK(m.good(), "cannot open ", (d / "merges.txt").string());
    std::string line, a, b;
    bool first = true;
    while (std::getline(m, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const bool header = first && line.starts_with("#version");
        first = false;
        if (line.empty() || header) continue;
        const size_t sp = line.find(' ');
        TT_CHECK(sp != std::string::npos && from_printable(line.substr(0, sp), a) && from_printable(line.substr(sp + 1), b),
                 "tokenizer: bad merge line '", line, "'");
        auto ia = t.ids_.find(a), ib = t.ids_.find(b);
        TT_CHECK(ia != t.ids_.end() && ib != t.ids_.end(), "tokenizer: merge '", line, "' uses unknown tokens");
        t.merges_.emplace_back(int32_t(ia->second), int32_t(ib->second));
    }
    t.finish();
    return t;
}

void Tokenizer::save(const std::string& dir) const {
    const std::filesystem::path d(dir);
    std::filesystem::create_directories(d);
    std::ofstream v(d / "vocab.json", std::ios::binary), m(d / "merges.txt", std::ios::binary), j(d / "tokenizer.json", std::ios::binary);
    std::vector<std::pair<int64_t, std::string>> order;
    for (auto& [b, id] : ids_) order.emplace_back(id, b);
    std::sort(order.begin(), order.end());
    v << '{';
    for (size_t i = 0; i < order.size(); ++i) v << (i ? "," : "") << json::quote(to_printable(order[i].second)) << ':' << order[i].first;
    v << "}\n";
    m << "#version: 0.2\n";
    for (auto [a, b] : merges_) m << to_printable(tokens_[size_t(a)]) << ' ' << to_printable(tokens_[size_t(b)]) << '\n';
    j << "{\"added_tokens\":[";
    bool first = true;
    for (auto& [s, id] : special_) {
        j << (first ? "" : ",") << "{\"id\":" << id << ",\"content\":" << json::quote(s) << '}';
        first = false;
    }
    j << "]";
    if (individual_digits_) j << ",\"pre_tokenizer\":{\"pretokenizers\":[{\"type\":\"Digits\",\"individual_digits\":true}]}";
    j << "}\n";
    v.close(), m.close(), j.close();
    TT_CHECK(v.good() && m.good() && j.good(), "tokenizer: writing to ", dir, " failed");
}

}  // namespace tt
