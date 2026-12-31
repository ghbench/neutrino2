#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>

// Minimal byte-level BPE tokenizer reading HuggingFace tokenizer.json (zero Python).
namespace fermion {

class BpeTokenizer {
public:
    std::unordered_map<std::string, int> token_to_id;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> merge_ranks;
    std::vector<std::pair<std::string, int>> added_tokens;
    int eos_id = 200006;

    bool load(const std::string& tokenizer_json_path) {
        std::ifstream ifs(tokenizer_json_path);
        if (!ifs) return false;
        nlohmann::json j;
        ifs >> j;

        auto& vocab = j["model"]["vocab"];
        int max_id = 0;
        for (auto it = vocab.begin(); it != vocab.end(); ++it) {
            int id = it.value().get<int>();
            if (id > max_id) max_id = id;
        }
        if (j.contains("added_tokens")) {
            for (auto& at : j["added_tokens"]) {
                int id = at["id"].get<int>();
                if (id > max_id) max_id = id;
            }
        }
        id_to_token.assign(max_id + 1, "");
        for (auto it = vocab.begin(); it != vocab.end(); ++it) {
            int id = it.value().get<int>();
            token_to_id[it.key()] = id;
            id_to_token[id] = it.key();
        }
        if (j.contains("added_tokens")) {
            for (auto& at : j["added_tokens"]) {
                std::string content = at["content"].get<std::string>();
                int id = at["id"].get<int>();
                token_to_id[content] = id;
                id_to_token[id] = content;
                added_tokens.push_back({content, id});
                if (content == "<|content_model_end_sampling|>" || content == "<|endoftext|>") {
                    if (content == "<|content_model_end_sampling|>") eos_id = id;
                }
            }
        }
        std::sort(added_tokens.begin(), added_tokens.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        auto& merges = j["model"]["merges"];
        for (size_t i = 0; i < merges.size(); ++i) {
            if (merges[i].is_string()) {
                merge_ranks[merges[i].get<std::string>()] = static_cast<int>(i);
            } else if (merges[i].is_array() && merges[i].size() == 2) {
                merge_ranks[merges[i][0].get<std::string>() + " " + merges[i][1].get<std::string>()] = static_cast<int>(i);
            }
        }
        build_byte_tables();
        return true;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        size_t pos = 0;
        while (pos < text.size()) {
            bool matched_special = false;
            for (const auto& sp : added_tokens) {
                if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                    ids.push_back(sp.second);
                    pos += sp.first.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) continue;

            size_t next_sp = text.size();
            for (const auto& sp : added_tokens) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && f < next_sp) next_sp = f;
            }
            encode_chunk(text.substr(pos, next_sp - pos), ids);
            pos = next_sp;
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string bpe_str;
        for (int id : ids) {
            if (id >= 0 && id < static_cast<int>(id_to_token.size())) {
                bpe_str += id_to_token[id];
            }
        }
        // Convert GPT-2 unicode codepoints back to raw UTF-8 bytes
        std::string out;
        for (size_t i = 0; i < bpe_str.size();) {
            uint32_t cp = 0;
            uint8_t c0 = static_cast<uint8_t>(bpe_str[i]);
            if (c0 < 0x80) { cp = c0; i += 1; }
            else if ((c0 & 0xE0) == 0xC0 && i + 1 < bpe_str.size()) {
                cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(bpe_str[i + 1]) & 0x3F); i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < bpe_str.size()) {
                cp = ((c0 & 0x0F) << 12) | ((static_cast<uint8_t>(bpe_str[i + 1]) & 0x3F) << 6) | (static_cast<uint8_t>(bpe_str[i + 2]) & 0x3F); i += 3;
            } else { i += 1; continue; }
            auto it = unicode_to_byte.find(cp);
            if (it != unicode_to_byte.end()) out.push_back(static_cast<char>(it->second));
            else out += bpe_str.substr(i - 1, 1);
        }
        return out;
    }

private:
    std::vector<std::string> byte_to_unicode;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte;

    void build_byte_tables() {
        byte_to_unicode.resize(256);
        std::vector<bool> direct(256, false);
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            unicode_to_byte[cp] = static_cast<uint8_t>(b);
            if (cp < 0x80) byte_to_unicode[b] = std::string(1, static_cast<char>(cp));
            else {
                byte_to_unicode[b].push_back(static_cast<char>(0xC0 | (cp >> 6)));
                byte_to_unicode[b].push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
    }

    void encode_chunk(const std::string& chunk, std::vector<int>& out_ids) const {
        if (chunk.empty()) return;
        const int n = static_cast<int>(chunk.size());
        struct Node {
            std::string tok;
            int prev;
            int next;
            int ver;
            bool alive;
        };
        struct Cand {
            int rank;
            int l;
            int r;
            int l_ver;
            int r_ver;
            bool operator>(const Cand& o) const {
                return rank != o.rank ? rank > o.rank : l > o.l;
            }
        };

        std::vector<Node> nodes(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            uint8_t b = static_cast<uint8_t>(chunk[static_cast<size_t>(i)]);
            nodes[static_cast<size_t>(i)] = {byte_to_unicode[b], i - 1, (i + 1 < n) ? (i + 1) : -1, 0, true};
        }

        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0 || !nodes[l].alive || !nodes[r].alive) return;
            auto it = merge_ranks.find(nodes[l].tok + " " + nodes[r].tok);
            if (it != merge_ranks.end()) {
                pq.push({it->second, l, r, nodes[l].ver, nodes[r].ver});
            }
        };

        for (int i = 0; i + 1 < n; ++i) push_pair(i, i + 1);

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            if (!nodes[c.l].alive || !nodes[c.r].alive) continue;
            if (nodes[c.l].ver != c.l_ver || nodes[c.r].ver != c.r_ver) continue;
            if (nodes[c.l].next != c.r) continue;

            nodes[c.l].tok += nodes[c.r].tok;
            nodes[c.l].ver++;
            nodes[c.r].alive = false;

            int rr = nodes[c.r].next;
            nodes[c.l].next = rr;
            if (rr >= 0) nodes[rr].prev = c.l;

            push_pair(nodes[c.l].prev, c.l);
            push_pair(c.l, rr);
        }

        for (int i = 0; i >= 0; i = nodes[i].next) {
            if (!nodes[i].alive) continue;
            auto it = token_to_id.find(nodes[i].tok);
            if (it != token_to_id.end()) out_ids.push_back(it->second);
        }
    }
};

} // namespace fermion
