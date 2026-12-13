#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai::vector_index {

enum class Metric : std::uint32_t {
    Cosine = 0,
    L2 = 1,
    InnerProduct = 2
};

enum class IndexType : std::uint32_t {
    Flat = 0,
    LSH = 1,
    IVF = 2
};

struct SearchResult {
    std::uint64_t id = 0;
    double score = 0.0;
};

struct IndexConfig {
    std::size_t dim = 128;
    Metric metric = Metric::Cosine;
    IndexType index_type = IndexType::Flat;
    std::size_t num_buckets = 16;
    std::size_t num_tables = 4;
    std::size_t num_bits = 8;
    std::size_t nprobe = 3;
    std::size_t ivf_kmeans_iters = 10;
    std::uint64_t seed = 42;
};

class VectorIndex {
public:
    explicit VectorIndex(const IndexConfig& config)
        : config_(config) {
        if (config_.dim == 0) {
            throw std::invalid_argument("Vector dimension must be positive");
        }
        if (config_.index_type == IndexType::LSH) {
            if (config_.num_tables == 0 || config_.num_bits == 0 || config_.num_bits > 30) {
                throw std::invalid_argument("LSH requires num_tables >= 1 and 1 <= num_bits <= 30");
            }
            init_lsh();
        } else if (config_.index_type == IndexType::IVF) {
            if (config_.num_buckets == 0 || config_.nprobe == 0) {
                throw std::invalid_argument("IVF requires num_buckets >= 1 and nprobe >= 1");
            }
        }
    }

    VectorIndex(std::size_t dim,
                Metric metric = Metric::Cosine,
                IndexType index_type = IndexType::Flat)
        : VectorIndex(IndexConfig{dim, metric, index_type}) {}

    void add(std::uint64_t id, const std::vector<float>& vec) {
        validate_vector(vec);
        if (id_to_slot_.find(id) != id_to_slot_.end()) {
            throw std::invalid_argument("Duplicate vector id");
        }
        const std::size_t slot = vectors_.size();
        vectors_.push_back(vec);
        norms_.push_back(compute_norm(vec));
        ids_.push_back(id);
        id_to_slot_[id] = slot;

        if (config_.index_type == IndexType::LSH) {
            insert_into_lsh(slot, vec);
        } else if (config_.index_type == IndexType::IVF) {
            if (centroids_.empty()) {
                centroids_.push_back(vec);
                ivf_lists_.resize(1);
                ivf_lists_[0].push_back(slot);
            } else if (centroids_.size() < config_.num_buckets) {
                centroids_.push_back(vec);
                ivf_lists_.resize(centroids_.size());
                ivf_lists_.back().push_back(slot);
            } else {
                const std::size_t c = nearest_centroid(vec);
                ivf_lists_[c].push_back(slot);
            }
        }
    }

    bool remove(std::uint64_t id) {
        auto it = id_to_slot_.find(id);
        if (it == id_to_slot_.end()) {
            return false;
        }
        const std::size_t slot = it->second;
        const std::size_t last_slot = vectors_.size() - 1;
        if (slot != last_slot) {
            const std::uint64_t moved_id = ids_[last_slot];
            vectors_[slot] = std::move(vectors_[last_slot]);
            norms_[slot] = norms_[last_slot];
            ids_[slot] = moved_id;
            id_to_slot_[moved_id] = slot;
        }
        vectors_.pop_back();
        norms_.pop_back();
        ids_.pop_back();
        id_to_slot_.erase(it);

        if (config_.index_type != IndexType::Flat) {
            rebuild_index();
        }
        return true;
    }

    void rebuild_index() {
        if (config_.index_type == IndexType::LSH) {
            for (auto& tbl : lsh_tables_) {
                tbl.clear();
            }
            for (std::size_t slot = 0; slot < vectors_.size(); ++slot) {
                insert_into_lsh(slot, vectors_[slot]);
            }
        } else if (config_.index_type == IndexType::IVF) {
            build_ivf_kmeans();
        }
    }

    std::vector<SearchResult> search(const std::vector<float>& query, std::size_t top_k) const {
        validate_vector(query);
        if (top_k == 0 || vectors_.empty()) {
            return {};
        }

        const double q_norm = compute_norm(query);
        std::vector<std::size_t> candidates;

        if (config_.index_type == IndexType::Flat) {
            candidates.resize(vectors_.size());
            for (std::size_t i = 0; i < vectors_.size(); ++i) {
                candidates[i] = i;
            }
        } else if (config_.index_type == IndexType::LSH) {
            std::unordered_set<std::size_t> seen;
            for (std::size_t t = 0; t < config_.num_tables; ++t) {
                const std::uint32_t h = lsh_hash(t, query);
                auto bucket_it = lsh_tables_[t].find(h);
                if (bucket_it != lsh_tables_[t].end()) {
                    for (std::size_t slot : bucket_it->second) {
                        if (seen.insert(slot).second) {
                            candidates.push_back(slot);
                        }
                    }
                }
            }
            if (candidates.size() < top_k) {
                for (std::size_t t = 0; t < config_.num_tables; ++t) {
                    const std::uint32_t h = lsh_hash(t, query);
                    for (std::size_t b = 0; b < config_.num_bits; ++b) {
                        const std::uint32_t nh = h ^ (1U << b);
                        auto bucket_it = lsh_tables_[t].find(nh);
                        if (bucket_it != lsh_tables_[t].end()) {
                            for (std::size_t slot : bucket_it->second) {
                                if (seen.insert(slot).second) {
                                    candidates.push_back(slot);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            const std::size_t k_probe = std::min(config_.nprobe, centroids_.size());
            std::vector<std::pair<double, std::size_t>> c_dists;
            c_dists.reserve(centroids_.size());
            for (std::size_t c = 0; c < centroids_.size(); ++c) {
                c_dists.push_back({l2_squared(query, centroids_[c]), c});
            }
            std::partial_sort(c_dists.begin(),
                              c_dists.begin() + static_cast<std::ptrdiff_t>(k_probe),
                              c_dists.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
            for (std::size_t p = 0; p < k_probe; ++p) {
                const auto& list = ivf_lists_[c_dists[p].second];
                candidates.insert(candidates.end(), list.begin(), list.end());
            }
        }

        std::vector<SearchResult> results;
        results.reserve(candidates.size());
        for (std::size_t slot : candidates) {
            results.push_back({ids_[slot], score_pair(query, q_norm, vectors_[slot], norms_[slot])});
        }

        const std::size_t keep = std::min(top_k, results.size());
        auto cmp = [this](const SearchResult& a, const SearchResult& b) {
            if (config_.metric == Metric::L2) {
                return a.score < b.score;
            }
            return a.score > b.score;
        };
        std::partial_sort(results.begin(),
                          results.begin() + static_cast<std::ptrdiff_t>(keep),
                          results.end(),
                          cmp);
        results.resize(keep);
        return results;
    }

    void save(const std::string& filepath) const {
        std::ofstream out(filepath, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open file for saving VectorIndex");
        }
        const std::uint64_t magic = 0x5649445830303031ULL;
        const std::uint64_t dim = config_.dim;
        const std::uint32_t metric = static_cast<std::uint32_t>(config_.metric);
        const std::uint32_t itype = static_cast<std::uint32_t>(config_.index_type);
        const std::uint64_t nb = config_.num_buckets;
        const std::uint64_t nt = config_.num_tables;
        const std::uint64_t nbits = config_.num_bits;
        const std::uint64_t np = config_.nprobe;
        const std::uint64_t iters = config_.ivf_kmeans_iters;
        const std::uint64_t seed = config_.seed;
        const std::uint64_t count = vectors_.size();

        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
        out.write(reinterpret_cast<const char*>(&itype), sizeof(itype));
        out.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
        out.write(reinterpret_cast<const char*>(&nt), sizeof(nt));
        out.write(reinterpret_cast<const char*>(&nbits), sizeof(nbits));
        out.write(reinterpret_cast<const char*>(&np), sizeof(np));
        out.write(reinterpret_cast<const char*>(&iters), sizeof(iters));
        out.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));

        for (std::size_t i = 0; i < count; ++i) {
            out.write(reinterpret_cast<const char*>(&ids_[i]), sizeof(std::uint64_t));
            out.write(reinterpret_cast<const char*>(vectors_[i].data()),
                      static_cast<std::streamsize>(config_.dim * sizeof(float)));
        }
        if (!out) {
            throw std::runtime_error("Error writing VectorIndex to file");
        }
    }

    static VectorIndex load(const std::string& filepath) {
        std::ifstream in(filepath, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Failed to open file for loading VectorIndex");
        }
        std::uint64_t magic = 0;
        std::uint64_t dim = 0;
        std::uint32_t metric = 0;
        std::uint32_t itype = 0;
        std::uint64_t nb = 0;
        std::uint64_t nt = 0;
        std::uint64_t nbits = 0;
        std::uint64_t np = 0;
        std::uint64_t iters = 0;
        std::uint64_t seed = 0;
        std::uint64_t count = 0;

        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        in.read(reinterpret_cast<char*>(&metric), sizeof(metric));
        in.read(reinterpret_cast<char*>(&itype), sizeof(itype));
        in.read(reinterpret_cast<char*>(&nb), sizeof(nb));
        in.read(reinterpret_cast<char*>(&nt), sizeof(nt));
        in.read(reinterpret_cast<char*>(&nbits), sizeof(nbits));
        in.read(reinterpret_cast<char*>(&np), sizeof(np));
        in.read(reinterpret_cast<char*>(&iters), sizeof(iters));
        in.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));

        if (!in || magic != 0x5649445830303031ULL) {
            throw std::runtime_error("Invalid VectorIndex file format");
        }

        IndexConfig cfg;
        cfg.dim = static_cast<std::size_t>(dim);
        cfg.metric = static_cast<Metric>(metric);
        cfg.index_type = static_cast<IndexType>(itype);
        cfg.num_buckets = static_cast<std::size_t>(nb);
        cfg.num_tables = static_cast<std::size_t>(nt);
        cfg.num_bits = static_cast<std::size_t>(nbits);
        cfg.nprobe = static_cast<std::size_t>(np);
        cfg.ivf_kmeans_iters = static_cast<std::size_t>(iters);
        cfg.seed = seed;

        VectorIndex idx(cfg);
        std::vector<float> vec(cfg.dim);
        for (std::uint64_t i = 0; i < count; ++i) {
            std::uint64_t id = 0;
            in.read(reinterpret_cast<char*>(&id), sizeof(id));
            in.read(reinterpret_cast<char*>(vec.data()),
                    static_cast<std::streamsize>(cfg.dim * sizeof(float)));
            if (!in) {
                throw std::runtime_error("Truncated VectorIndex file");
            }
            idx.add(id, vec);
        }
        if (cfg.index_type == IndexType::IVF) {
            idx.rebuild_index();
        }
        return idx;
    }

    bool contains(std::uint64_t id) const {
        return id_to_slot_.find(id) != id_to_slot_.end();
    }

    void clear() {
        vectors_.clear();
        norms_.clear();
        ids_.clear();
        id_to_slot_.clear();
        centroids_.clear();
        ivf_lists_.clear();
        for (auto& tbl : lsh_tables_) {
            tbl.clear();
        }
    }

    std::size_t size() const noexcept { return vectors_.size(); }
    std::size_t dim() const noexcept { return config_.dim; }
    Metric metric() const noexcept { return config_.metric; }
    IndexType index_type() const noexcept { return config_.index_type; }

private:
    IndexConfig config_;
    std::vector<std::vector<float>> vectors_;
    std::vector<double> norms_;
    std::vector<std::uint64_t> ids_;
    std::unordered_map<std::uint64_t, std::size_t> id_to_slot_;

    std::vector<std::vector<float>> lsh_planes_;
    std::vector<std::unordered_map<std::uint32_t, std::vector<std::size_t>>> lsh_tables_;

    std::vector<std::vector<float>> centroids_;
    std::vector<std::vector<std::size_t>> ivf_lists_;

    void validate_vector(const std::vector<float>& v) const {
        if (v.size() != config_.dim) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        for (float x : v) {
            if (!std::isfinite(x)) {
                throw std::invalid_argument("Vector contains non-finite value");
            }
        }
    }

    static double compute_norm(const std::vector<float>& v) noexcept {
        double sq = 0.0;
        for (float x : v) {
            const double d = static_cast<double>(x);
            sq += d * d;
        }
        return std::sqrt(sq);
    }

    static double l2_squared(const std::vector<float>& a, const std::vector<float>& b) noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum += diff * diff;
        }
        return sum;
    }

    double score_pair(const std::vector<float>& q,
                      double q_norm,
                      const std::vector<float>& v,
                      double v_norm) const noexcept {
        if (config_.metric == Metric::L2) {
            return std::sqrt(l2_squared(q, v));
        }
        double dot = 0.0;
        for (std::size_t i = 0; i < config_.dim; ++i) {
            dot += static_cast<double>(q[i]) * static_cast<double>(v[i]);
        }
        if (config_.metric == Metric::InnerProduct) {
            return dot;
        }
        const double denom = q_norm * v_norm;
        if (denom <= 1e-12) {
            return 0.0;
        }
        return std::max(-1.0, std::min(1.0, dot / denom));
    }

    void init_lsh() {
        std::mt19937_64 rng(config_.seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const std::size_t total_planes = config_.num_tables * config_.num_bits;
        lsh_planes_.assign(total_planes, std::vector<float>(config_.dim));
        for (auto& plane : lsh_planes_) {
            for (float& x : plane) {
                x = dist(rng);
            }
        }
        lsh_tables_.resize(config_.num_tables);
    }

    std::uint32_t lsh_hash(std::size_t table_idx, const std::vector<float>& vec) const noexcept {
        std::uint32_t h = 0;
        const std::size_t base = table_idx * config_.num_bits;
        for (std::size_t b = 0; b < config_.num_bits; ++b) {
            double dot = 0.0;
            const auto& plane = lsh_planes_[base + b];
            for (std::size_t d = 0; d < config_.dim; ++d) {
                dot += static_cast<double>(vec[d]) * static_cast<double>(plane[d]);
            }
            if (dot >= 0.0) {
                h |= (1U << b);
            }
        }
        return h;
    }

    void insert_into_lsh(std::size_t slot, const std::vector<float>& vec) {
        for (std::size_t t = 0; t < config_.num_tables; ++t) {
            const std::uint32_t h = lsh_hash(t, vec);
            lsh_tables_[t][h].push_back(slot);
        }
    }

    std::size_t nearest_centroid(const std::vector<float>& vec) const noexcept {
        std::size_t best_c = 0;
        double best_dist = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < centroids_.size(); ++c) {
            const double d = l2_squared(vec, centroids_[c]);
            if (d < best_dist) {
                best_dist = d;
                best_c = c;
            }
        }
        return best_c;
    }

    void build_ivf_kmeans() {
        centroids_.clear();
        ivf_lists_.clear();
        if (vectors_.empty()) {
            return;
        }
        const std::size_t k = std::min(config_.num_buckets, vectors_.size());
        centroids_.resize(k);
        for (std::size_t c = 0; c < k; ++c) {
            centroids_[c] = vectors_[c];
        }
        std::vector<std::size_t> assignments(vectors_.size(), 0);
        for (std::size_t iter = 0; iter < config_.ivf_kmeans_iters; ++iter) {
            for (std::size_t i = 0; i < vectors_.size(); ++i) {
                assignments[i] = nearest_centroid(vectors_[i]);
            }
            std::vector<std::vector<double>> accum(k, std::vector<double>(config_.dim, 0.0));
            std::vector<std::size_t> counts(k, 0);
            for (std::size_t i = 0; i < vectors_.size(); ++i) {
                const std::size_t c = assignments[i];
                ++counts[c];
                for (std::size_t d = 0; d < config_.dim; ++d) {
                    accum[c][d] += static_cast<double>(vectors_[i][d]);
                }
            }
            for (std::size_t c = 0; c < k; ++c) {
                if (counts[c] > 0) {
                    const double inv = 1.0 / static_cast<double>(counts[c]);
                    for (std::size_t d = 0; d < config_.dim; ++d) {
                        centroids_[c][d] = static_cast<float>(accum[c][d] * inv);
                    }
                }
            }
        }
        ivf_lists_.resize(k);
        for (std::size_t i = 0; i < vectors_.size(); ++i) {
            ivf_lists_[nearest_centroid(vectors_[i])].push_back(i);
        }
    }
};

}
