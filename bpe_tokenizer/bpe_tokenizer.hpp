#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <istream>
#include <limits>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ai {
namespace bpe_tokenizer {

namespace detail {

struct PairHash {
    std::size_t operator()(const std::pair<int, int>& p) const noexcept {
        const std::uint64_t a = static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.first));
        const std::uint64_t b = static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.second));
        std::uint64_t x = (a << 32) | b;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

inline std::string bytes_to_hex(const std::string& bytes) {
    static const char hex_digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (unsigned char c : bytes) {
        out.push_back(hex_digits[(c >> 4) & 0x0F]);
        out.push_back(hex_digits[c & 0x0F]);
    }
    return out;
}

inline std::string hex_to_bytes(const std::string& hex) {
    if (hex.size() % 2 != 0) {
        throw std::invalid_argument("BPETokenizer: invalid hex token encoding");
    }
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        throw std::invalid_argument("BPETokenizer: invalid hex character");
    };
    std::string out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        const int hi = nibble(hex[i]);
        const int lo = nibble(hex[i + 1]);
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

inline std::vector<std::string> pretokenize_segment(const std::string& text) {
    std::vector<std::string> chunks;
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        if (text[i] == ' ') {
            if (i + 1 < n && !std::isspace(static_cast<unsigned char>(text[i + 1]))) {
                std::size_t j = i + 1;
                while (j < n && !std::isspace(static_cast<unsigned char>(text[j]))) {
                    ++j;
                }
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else {
                chunks.emplace_back(1, ' ');
                ++i;
            }
        } else if (std::isspace(static_cast<unsigned char>(text[i]))) {
            chunks.emplace_back(1, text[i]);
            ++i;
        } else {
            std::size_t j = i;
            while (j < n && !std::isspace(static_cast<unsigned char>(text[j]))) {
                ++j;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
        }
    }
    return chunks;
}

}

class BPETokenizer {
public:
    explicit BPETokenizer(std::vector<std::string> special_tokens = {}) {
        init_base_vocab();
        for (const auto& tok : special_tokens) {
            add_special_token(tok);
        }
    }

    void add_special_token(const std::string& token) {
        if (token.empty()) {
            throw std::invalid_argument("BPETokenizer::add_special_token: special token must not be empty");
        }
        if (special_token_to_id_.find(token) != special_token_to_id_.end()) {
            return;
        }
        const int id = static_cast<int>(id_to_bytes_.size());
        id_to_bytes_.push_back(token);
        is_special_id_.push_back(true);
        token_to_id_[token] = id;
        special_token_to_id_[token] = id;
        special_tokens_.push_back(token);
    }

    void train(const std::vector<std::string>& corpus, std::size_t vocab_size) {
        if (corpus.empty()) {
            throw std::invalid_argument("BPETokenizer::train: corpus must not be empty");
        }

        const std::vector<std::string> saved_specials = special_tokens_;
        init_base_vocab();
        for (const auto& tok : saved_specials) {
            add_special_token(tok);
        }

        if (vocab_size < id_to_bytes_.size()) {
            throw std::invalid_argument(
                "BPETokenizer::train: vocab_size must be >= " + std::to_string(id_to_bytes_.size()));
        }

        std::unordered_map<std::string, std::size_t> chunk_counts;
        for (const auto& doc : corpus) {
            const auto segments = split_on_special_tokens(doc);
            for (const auto& seg : segments) {
                if (seg.second) {
                    continue;
                }
                const auto chunks = detail::pretokenize_segment(seg.first);
                for (const auto& ch : chunks) {
                    chunk_counts[ch] += 1;
                }
            }
        }

        struct WordSeq {
            std::vector<int> ids;
            std::size_t freq;
        };

        std::vector<WordSeq> sequences;
        sequences.reserve(chunk_counts.size());
        for (const auto& kv : chunk_counts) {
            WordSeq ws;
            ws.freq = kv.second;
            ws.ids.reserve(kv.first.size());
            for (unsigned char b : kv.first) {
                ws.ids.push_back(static_cast<int>(b));
            }
            sequences.push_back(std::move(ws));
        }

        while (id_to_bytes_.size() < vocab_size) {
            std::unordered_map<std::pair<int, int>, std::size_t, detail::PairHash> pair_counts;
            for (const auto& ws : sequences) {
                if (ws.ids.size() < 2) {
                    continue;
                }
                for (std::size_t i = 0; i + 1 < ws.ids.size(); ++i) {
                    pair_counts[{ws.ids[i], ws.ids[i + 1]}] += ws.freq;
                }
            }

            if (pair_counts.empty()) {
                break;
            }

            std::pair<int, int> best_pair{-1, -1};
            std::size_t best_freq = 0;
            for (const auto& kv : pair_counts) {
                if (kv.second > best_freq || (kv.second == best_freq && kv.first < best_pair)) {
                    best_freq = kv.second;
                    best_pair = kv.first;
                }
            }

            if (best_freq < 2) {
                break;
            }

            const int new_id = static_cast<int>(id_to_bytes_.size());
            const std::string merged_bytes =
                id_to_bytes_[static_cast<std::size_t>(best_pair.first)] +
                id_to_bytes_[static_cast<std::size_t>(best_pair.second)];

            id_to_bytes_.push_back(merged_bytes);
            is_special_id_.push_back(false);
            if (token_to_id_.find(merged_bytes) == token_to_id_.end()) {
                token_to_id_[merged_bytes] = new_id;
            }
            const std::size_t rank = merges_.size();
            merges_.push_back(best_pair);
            merge_ranks_[best_pair] = rank;
            merge_to_id_[best_pair] = new_id;

            for (auto& ws : sequences) {
                if (ws.ids.size() < 2) {
                    continue;
                }
                std::vector<int> next_ids;
                next_ids.reserve(ws.ids.size());
                std::size_t i = 0;
                while (i < ws.ids.size()) {
                    if (i + 1 < ws.ids.size() &&
                        ws.ids[i] == best_pair.first &&
                        ws.ids[i + 1] == best_pair.second) {
                        next_ids.push_back(new_id);
                        i += 2;
                    } else {
                        next_ids.push_back(ws.ids[i]);
                        ++i;
                    }
                }
                ws.ids = std::move(next_ids);
            }
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> result;
        const auto segments = split_on_special_tokens(text);
        for (const auto& seg : segments) {
            if (seg.second) {
                result.push_back(special_token_to_id_.at(seg.first));
                continue;
            }
            const auto chunks = detail::pretokenize_segment(seg.first);
            for (const auto& ch : chunks) {
                auto encoded_chunk = encode_chunk(ch);
                result.insert(result.end(), encoded_chunk.begin(), encoded_chunk.end());
            }
        }
        return result;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const {
        std::string out;
        for (int id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= id_to_bytes_.size()) {
                throw std::out_of_range("BPETokenizer::decode: token id out of range");
            }
            const std::size_t idx = static_cast<std::size_t>(id);
            if (skip_special_tokens && is_special_id_[idx]) {
                continue;
            }
            out += id_to_bytes_[idx];
        }
        return out;
    }

    void save_vocab(std::ostream& os) const {
        if (!os) {
            throw std::runtime_error("BPETokenizer::save_vocab: invalid output stream");
        }
        os << "BPE_VOCAB_V1\n";
        os << id_to_bytes_.size() << "\n";
        for (std::size_t i = 0; i < id_to_bytes_.size(); ++i) {
            os << i << " " << (is_special_id_[i] ? 1 : 0) << " "
               << detail::bytes_to_hex(id_to_bytes_[i]) << "\n";
        }
        os << merges_.size() << "\n";
        for (const auto& m : merges_) {
            const int merged_id = merge_to_id_.at(m);
            os << m.first << " " << m.second << " " << merged_id << "\n";
        }
    }

    void save_vocab(const std::string& filepath) const {
        std::ofstream ofs(filepath, std::ios::out | std::ios::binary);
        if (!ofs) {
            throw std::runtime_error("BPETokenizer::save_vocab: failed to open '" + filepath + "'");
        }
        save_vocab(ofs);
    }

    void load_vocab(std::istream& is) {
        if (!is) {
            throw std::runtime_error("BPETokenizer::load_vocab: invalid input stream");
        }
        std::string header;
        if (!(is >> header) || header != "BPE_VOCAB_V1") {
            throw std::invalid_argument("BPETokenizer::load_vocab: invalid vocabulary header");
        }

        std::size_t vocab_count = 0;
        if (!(is >> vocab_count) || vocab_count < 256) {
            throw std::invalid_argument("BPETokenizer::load_vocab: invalid vocabulary size");
        }

        id_to_bytes_.assign(vocab_count, {});
        is_special_id_.assign(vocab_count, false);
        token_to_id_.clear();
        special_token_to_id_.clear();
        special_tokens_.clear();
        merges_.clear();
        merge_ranks_.clear();
        merge_to_id_.clear();

        for (std::size_t i = 0; i < vocab_count; ++i) {
            std::size_t idx = 0;
            int special_flag = 0;
            std::string hex;
            if (!(is >> idx >> special_flag >> hex) || idx >= vocab_count) {
                throw std::invalid_argument("BPETokenizer::load_vocab: malformed token entry");
            }
            const std::string bytes = detail::hex_to_bytes(hex);
            id_to_bytes_[idx] = bytes;
            is_special_id_[idx] = (special_flag != 0);
            if (is_special_id_[idx]) {
                special_token_to_id_[bytes] = static_cast<int>(idx);
                special_tokens_.push_back(bytes);
                token_to_id_[bytes] = static_cast<int>(idx);
            } else if (token_to_id_.find(bytes) == token_to_id_.end()) {
                token_to_id_[bytes] = static_cast<int>(idx);
            }
        }

        std::size_t merge_count = 0;
        if (!(is >> merge_count)) {
            throw std::invalid_argument("BPETokenizer::load_vocab: missing merge count");
        }
        for (std::size_t i = 0; i < merge_count; ++i) {
            int left = 0;
            int right = 0;
            int merged = 0;
            if (!(is >> left >> right >> merged)) {
                throw std::invalid_argument("BPETokenizer::load_vocab: malformed merge entry");
            }
            if (left < 0 || right < 0 || merged < 0 ||
                static_cast<std::size_t>(merged) >= id_to_bytes_.size()) {
                throw std::invalid_argument("BPETokenizer::load_vocab: merge token id out of range");
            }
            const std::pair<int, int> pair{left, right};
            merge_ranks_[pair] = merges_.size();
            merge_to_id_[pair] = merged;
            merges_.push_back(pair);
        }
    }

    void load_vocab(const std::string& filepath) {
        std::ifstream ifs(filepath, std::ios::in | std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("BPETokenizer::load_vocab: failed to open '" + filepath + "'");
        }
        load_vocab(ifs);
    }

    std::size_t vocab_size() const { return id_to_bytes_.size(); }

    int token_to_id(const std::string& token) const {
        auto it = token_to_id_.find(token);
        if (it == token_to_id_.end()) {
            throw std::out_of_range("BPETokenizer::token_to_id: unknown token");
        }
        return it->second;
    }

    std::string id_to_token(int id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_bytes_.size()) {
            throw std::out_of_range("BPETokenizer::id_to_token: token id out of range");
        }
        return id_to_bytes_[static_cast<std::size_t>(id)];
    }

    bool is_special_token(int id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= is_special_id_.size()) {
            return false;
        }
        return is_special_id_[static_cast<std::size_t>(id)];
    }

    const std::vector<std::string>& special_tokens() const { return special_tokens_; }
    const std::vector<std::pair<int, int>>& merges() const { return merges_; }

private:
    void init_base_vocab() {
        id_to_bytes_.clear();
        is_special_id_.clear();
        token_to_id_.clear();
        special_token_to_id_.clear();
        special_tokens_.clear();
        merges_.clear();
        merge_ranks_.clear();
        merge_to_id_.clear();

        id_to_bytes_.reserve(256);
        is_special_id_.assign(256, false);
        for (int b = 0; b < 256; ++b) {
            std::string s(1, static_cast<char>(b));
            token_to_id_[s] = b;
            id_to_bytes_.push_back(std::move(s));
        }
    }

    std::vector<std::pair<std::string, bool>> split_on_special_tokens(const std::string& text) const {
        std::vector<std::pair<std::string, bool>> segments;
        if (special_tokens_.empty()) {
            if (!text.empty()) {
                segments.emplace_back(text, false);
            }
            return segments;
        }

        std::vector<std::string> sorted_specials = special_tokens_;
        std::sort(sorted_specials.begin(), sorted_specials.end(), [](const std::string& a, const std::string& b) {
            return a.size() > b.size();
        });

        std::size_t pos = 0;
        std::size_t normal_start = 0;
        while (pos < text.size()) {
            bool matched = false;
            for (const auto& tok : sorted_specials) {
                if (pos + tok.size() <= text.size() && text.compare(pos, tok.size(), tok) == 0) {
                    if (pos > normal_start) {
                        segments.emplace_back(text.substr(normal_start, pos - normal_start), false);
                    }
                    segments.emplace_back(tok, true);
                    pos += tok.size();
                    normal_start = pos;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                ++pos;
            }
        }
        if (normal_start < text.size()) {
            segments.emplace_back(text.substr(normal_start), false);
        }
        return segments;
    }

    std::vector<int> encode_chunk(const std::string& chunk) const {
        std::vector<int> ids;
        ids.reserve(chunk.size());
        for (unsigned char b : chunk) {
            ids.push_back(static_cast<int>(b));
        }

        while (ids.size() >= 2) {
            std::size_t best_rank = std::numeric_limits<std::size_t>::max();
            std::pair<int, int> best_pair{-1, -1};
            for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                const std::pair<int, int> p{ids[i], ids[i + 1]};
                auto it = merge_ranks_.find(p);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pair = p;
                }
            }
            if (best_rank == std::numeric_limits<std::size_t>::max()) {
                break;
            }
            const int merged_id = merge_to_id_.at(best_pair);
            std::vector<int> next_ids;
            next_ids.reserve(ids.size());
            std::size_t i = 0;
            while (i < ids.size()) {
                if (i + 1 < ids.size() && ids[i] == best_pair.first && ids[i + 1] == best_pair.second) {
                    next_ids.push_back(merged_id);
                    i += 2;
                } else {
                    next_ids.push_back(ids[i]);
                    ++i;
                }
            }
            ids = std::move(next_ids);
        }
        return ids;
    }

    std::vector<std::string> id_to_bytes_;
    std::vector<bool> is_special_id_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> special_token_to_id_;
    std::vector<std::string> special_tokens_;
    std::vector<std::pair<int, int>> merges_;
    std::unordered_map<std::pair<int, int>, std::size_t, detail::PairHash> merge_ranks_;
    std::unordered_map<std::pair<int, int>, int, detail::PairHash> merge_to_id_;
};

}
}
