#pragma once
// Byte-level byte-pair encoding, compatible with GPT-2 style vocabularies.
//
// Text is split by the GPT-2 pattern (contractions, letters, numbers, other
// symbols, whitespace), each piece is spelled in bytes, and the
// lowest-ranked merge is applied until none is left. When every byte is a token
// (always true for trained vocabularies and GPT-2), any input, valid UTF-8 or
// not, encodes and decodes to itself. Some published vocabularies lack a few
// control bytes; those are skipped, as the Hugging Face tokenizers do.

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tt {

class Tokenizer {
public:
    // Learns merges from text until the vocabulary has vocab_size entries (256
    // bytes + merges + special tokens) or no pair occurs twice.
    static Tokenizer train(std::string_view text, int64_t vocab_size, const std::vector<std::string>& special = {});
    // Reads vocab.json and merges.txt from a directory, plus added tokens and
    // digit splitting from tokenizer.json if it exists (the Hugging Face layout).
    static Tokenizer load(const std::string& dir);
    void save(const std::string& dir) const;

    // With parse_special, special tokens written in the text become their ids;
    // leave it off for untrusted text.
    std::vector<int64_t> encode(std::string_view text, bool parse_special = false) const;
    std::string decode(const std::vector<int64_t>& ids) const;
    std::string token_bytes(int64_t id) const;

    int64_t vocab_size() const { return int64_t(tokens_.size()); }
    bool covers_all_bytes() const;
    int64_t special_id(const std::string& s) const;  // -1 if unknown

private:
    struct Merge {
        int32_t rank, id;
    };
    void add_token(int64_t id, std::string bytes);
    void finish();
    void encode_piece(std::string_view piece, std::vector<int64_t>& out) const;
    void encode_text(std::string_view text, std::vector<int64_t>& out) const;

    std::vector<std::string> tokens_;                 // id -> bytes
    std::unordered_map<std::string, int64_t> ids_;    // bytes -> id (ordinary tokens)
    std::map<std::string, int64_t> special_;
    std::vector<std::pair<int32_t, int32_t>> merges_;  // in rank order
    std::unordered_map<uint64_t, Merge> merge_of_;
    int32_t byte_id_[256] = {};
    bool individual_digits_ = false;
};

namespace detail {
// The pre-tokeniser: pieces concatenate to the input.
std::vector<std::string_view> gpt2_split(std::string_view text, bool individual_digits);
}  // namespace detail

}  // namespace tt
