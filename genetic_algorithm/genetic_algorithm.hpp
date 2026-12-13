#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::genetic_algorithm {

enum class SelectionMethod {
    Tournament,
    RouletteWheel
};

enum class CrossoverMethod {
    SinglePoint,
    Uniform,
    BLXAlpha
};

enum class MutationMethod {
    Gaussian,
    BitFlip
};

struct GAConfig {
    std::size_t population_size = 50;
    std::size_t chromosome_length = 10;
    std::size_t generations = 100;
    std::size_t elitism_count = 2;
    double crossover_rate = 0.8;
    double mutation_rate = 0.1;
    double mutation_std = 0.1;
    double blx_alpha = 0.5;
    std::size_t tournament_size = 3;
    double min_gene = -1.0;
    double max_gene = 1.0;
    SelectionMethod selection = SelectionMethod::Tournament;
    CrossoverMethod crossover = CrossoverMethod::BLXAlpha;
    MutationMethod mutation = MutationMethod::Gaussian;
    std::uint64_t seed = 42;
};

template <typename Genome>
struct EvolutionResult {
    Genome best_genome;
    double best_fitness = -std::numeric_limits<double>::infinity();
    std::vector<double> fitness_history;
    std::size_t generations_run = 0;
};

struct TournamentSelection {
    std::size_t tournament_size = 3;

    std::size_t operator()(const std::vector<double>& fitnesses, std::mt19937_64& rng) const {
        if (fitnesses.empty()) {
            throw std::invalid_argument("Population fitnesses must not be empty");
        }
        const std::size_t k = std::max<std::size_t>(1, std::min(tournament_size, fitnesses.size()));
        std::uniform_int_distribution<std::size_t> dist(0, fitnesses.size() - 1);
        std::size_t best_idx = dist(rng);
        double best_fit = fitnesses[best_idx];
        for (std::size_t i = 1; i < k; ++i) {
            const std::size_t idx = dist(rng);
            if (fitnesses[idx] > best_fit) {
                best_fit = fitnesses[idx];
                best_idx = idx;
            }
        }
        return best_idx;
    }
};

struct RouletteWheelSelection {
    std::size_t operator()(const std::vector<double>& fitnesses, std::mt19937_64& rng) const {
        if (fitnesses.empty()) {
            throw std::invalid_argument("Population fitnesses must not be empty");
        }
        const double min_fit = *std::min_element(fitnesses.begin(), fitnesses.end());
        const double shift = (min_fit < 0.0) ? (-min_fit + 1e-9) : 1e-9;
        double total = 0.0;
        for (double f : fitnesses) {
            total += (f + shift);
        }
        if (total <= 0.0 || !std::isfinite(total)) {
            std::uniform_int_distribution<std::size_t> dist(0, fitnesses.size() - 1);
            return dist(rng);
        }
        std::uniform_real_distribution<double> dist(0.0, total);
        const double target = dist(rng);
        double accum = 0.0;
        for (std::size_t i = 0; i < fitnesses.size(); ++i) {
            accum += (fitnesses[i] + shift);
            if (accum >= target) {
                return i;
            }
        }
        return fitnesses.size() - 1;
    }
};

struct SinglePointCrossover {
    template <typename T>
    std::pair<std::vector<T>, std::vector<T>> operator()(const std::vector<T>& p1,
                                                         const std::vector<T>& p2,
                                                         std::mt19937_64& rng) const {
        if (p1.size() != p2.size() || p1.empty()) {
            throw std::invalid_argument("Parents must be non-empty and of equal length");
        }
        std::vector<T> c1 = p1;
        std::vector<T> c2 = p2;
        if (p1.size() > 1) {
            std::uniform_int_distribution<std::size_t> cut_dist(1, p1.size() - 1);
            const std::size_t cut = cut_dist(rng);
            for (std::size_t i = cut; i < p1.size(); ++i) {
                std::swap(c1[i], c2[i]);
            }
        }
        return {std::move(c1), std::move(c2)};
    }
};

struct UniformCrossover {
    double swap_prob = 0.5;

    template <typename T>
    std::pair<std::vector<T>, std::vector<T>> operator()(const std::vector<T>& p1,
                                                         const std::vector<T>& p2,
                                                         std::mt19937_64& rng) const {
        if (p1.size() != p2.size() || p1.empty()) {
            throw std::invalid_argument("Parents must be non-empty and of equal length");
        }
        std::vector<T> c1 = p1;
        std::vector<T> c2 = p2;
        std::bernoulli_distribution swap_dist(swap_prob);
        for (std::size_t i = 0; i < p1.size(); ++i) {
            if (swap_dist(rng)) {
                std::swap(c1[i], c2[i]);
            }
        }
        return {std::move(c1), std::move(c2)};
    }
};

struct BLXAlphaCrossover {
    double alpha = 0.5;
    double min_gene = -1.0;
    double max_gene = 1.0;

    std::pair<std::vector<double>, std::vector<double>> operator()(const std::vector<double>& p1,
                                                                   const std::vector<double>& p2,
                                                                   std::mt19937_64& rng) const {
        if (p1.size() != p2.size() || p1.empty()) {
            throw std::invalid_argument("Parents must be non-empty and of equal length");
        }
        std::vector<double> c1(p1.size());
        std::vector<double> c2(p1.size());
        for (std::size_t i = 0; i < p1.size(); ++i) {
            const double lo = std::min(p1[i], p2[i]);
            const double hi = std::max(p1[i], p2[i]);
            const double range = hi - lo;
            const double low_bound = std::max(min_gene, lo - alpha * range);
            const double high_bound = std::min(max_gene, hi + alpha * range);
            std::uniform_real_distribution<double> dist(low_bound, high_bound);
            c1[i] = dist(rng);
            c2[i] = dist(rng);
        }
        return {std::move(c1), std::move(c2)};
    }
};

struct GaussianMutation {
    double mutation_rate = 0.1;
    double mutation_std = 0.1;
    double min_gene = -1.0;
    double max_gene = 1.0;

    void operator()(std::vector<double>& genome, std::mt19937_64& rng) const {
        std::bernoulli_distribution mutate_dist(mutation_rate);
        std::normal_distribution<double> noise_dist(0.0, mutation_std);
        for (double& gene : genome) {
            if (mutate_dist(rng)) {
                gene = std::max(min_gene, std::min(max_gene, gene + noise_dist(rng)));
            }
        }
    }
};

struct BitFlipMutation {
    double mutation_rate = 0.05;

    void operator()(std::vector<std::uint8_t>& genome, std::mt19937_64& rng) const {
        std::bernoulli_distribution mutate_dist(mutation_rate);
        for (std::uint8_t& bit : genome) {
            if (mutate_dist(rng)) {
                bit = (bit == 0) ? 1 : 0;
            }
        }
    }
};

class RealValuedGA {
public:
    using Genome = std::vector<double>;

    explicit RealValuedGA(const GAConfig& config)
        : config_(config), rng_(config.seed) {
        validate_config(config_);
        init_population();
    }

    template <typename FitnessFn>
    EvolutionResult<Genome> evolve(FitnessFn fitness_fn) {
        EvolutionResult<Genome> result;
        result.fitness_history.reserve(config_.generations);
        std::vector<double> fitnesses(config_.population_size, 0.0);

        for (std::size_t gen = 0; gen < config_.generations; ++gen) {
            for (std::size_t i = 0; i < config_.population_size; ++i) {
                const double f = static_cast<double>(fitness_fn(population_[i]));
                if (!std::isfinite(f)) {
                    throw std::invalid_argument("Fitness function returned non-finite value");
                }
                fitnesses[i] = f;
                if (f > result.best_fitness) {
                    result.best_fitness = f;
                    result.best_genome = population_[i];
                }
            }

            std::vector<std::size_t> order(config_.population_size);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&fitnesses](std::size_t a, std::size_t b) {
                return fitnesses[a] > fitnesses[b];
            });
            result.fitness_history.push_back(fitnesses[order[0]]);

            std::vector<Genome> next_pop;
            next_pop.reserve(config_.population_size);
            for (std::size_t e = 0; e < config_.elitism_count; ++e) {
                next_pop.push_back(population_[order[e]]);
            }

            std::bernoulli_distribution cx_dist(config_.crossover_rate);
            GaussianMutation mutator{config_.mutation_rate, config_.mutation_std, config_.min_gene, config_.max_gene};

            while (next_pop.size() < config_.population_size) {
                const std::size_t i1 = select_parent(fitnesses);
                const std::size_t i2 = select_parent(fitnesses);
                std::pair<Genome, Genome> children = {population_[i1], population_[i2]};
                if (cx_dist(rng_)) {
                    children = crossover_pair(population_[i1], population_[i2]);
                }
                mutator(children.first, rng_);
                next_pop.push_back(std::move(children.first));
                if (next_pop.size() < config_.population_size) {
                    mutator(children.second, rng_);
                    next_pop.push_back(std::move(children.second));
                }
            }
            population_ = std::move(next_pop);
        }

        for (std::size_t i = 0; i < config_.population_size; ++i) {
            const double f = static_cast<double>(fitness_fn(population_[i]));
            if (!std::isfinite(f)) {
                throw std::invalid_argument("Fitness function returned non-finite value");
            }
            if (f > result.best_fitness) {
                result.best_fitness = f;
                result.best_genome = population_[i];
            }
        }
        result.generations_run = config_.generations;
        return result;
    }

    const std::vector<Genome>& population() const noexcept { return population_; }
    const GAConfig& config() const noexcept { return config_; }

private:
    GAConfig config_;
    std::vector<Genome> population_;
    std::mt19937_64 rng_;

    static void validate_config(const GAConfig& cfg) {
        if (cfg.population_size < 2 || cfg.chromosome_length == 0 || cfg.generations == 0) {
            throw std::invalid_argument("population_size >= 2, chromosome_length > 0, and generations > 0 required");
        }
        if (cfg.elitism_count >= cfg.population_size) {
            throw std::invalid_argument("elitism_count must be strictly less than population_size");
        }
        if (cfg.crossover_rate < 0.0 || cfg.crossover_rate > 1.0 ||
            cfg.mutation_rate < 0.0 || cfg.mutation_rate > 1.0) {
            throw std::invalid_argument("crossover_rate and mutation_rate must be in [0, 1]");
        }
        if (cfg.min_gene > cfg.max_gene) {
            throw std::invalid_argument("min_gene must not exceed max_gene");
        }
    }

    void init_population() {
        std::uniform_real_distribution<double> dist(config_.min_gene, config_.max_gene);
        population_.assign(config_.population_size, Genome(config_.chromosome_length));
        for (Genome& ind : population_) {
            for (double& gene : ind) {
                gene = dist(rng_);
            }
        }
    }

    std::size_t select_parent(const std::vector<double>& fitnesses) {
        if (config_.selection == SelectionMethod::RouletteWheel) {
            return RouletteWheelSelection{}(fitnesses, rng_);
        }
        return TournamentSelection{config_.tournament_size}(fitnesses, rng_);
    }

    std::pair<Genome, Genome> crossover_pair(const Genome& p1, const Genome& p2) {
        switch (config_.crossover) {
            case CrossoverMethod::SinglePoint:
                return SinglePointCrossover{}(p1, p2, rng_);
            case CrossoverMethod::Uniform:
                return UniformCrossover{0.5}(p1, p2, rng_);
            case CrossoverMethod::BLXAlpha:
            default:
                return BLXAlphaCrossover{config_.blx_alpha, config_.min_gene, config_.max_gene}(p1, p2, rng_);
        }
    }
};

class BinaryGA {
public:
    using Genome = std::vector<std::uint8_t>;

    explicit BinaryGA(const GAConfig& config)
        : config_(config), rng_(config.seed) {
        if (config_.population_size < 2 || config_.chromosome_length == 0 || config_.generations == 0) {
            throw std::invalid_argument("population_size >= 2, chromosome_length > 0, and generations > 0 required");
        }
        if (config_.elitism_count >= config_.population_size) {
            throw std::invalid_argument("elitism_count must be strictly less than population_size");
        }
        if (config_.crossover_rate < 0.0 || config_.crossover_rate > 1.0 ||
            config_.mutation_rate < 0.0 || config_.mutation_rate > 1.0) {
            throw std::invalid_argument("crossover_rate and mutation_rate must be in [0, 1]");
        }
        init_population();
    }

    template <typename FitnessFn>
    EvolutionResult<Genome> evolve(FitnessFn fitness_fn) {
        EvolutionResult<Genome> result;
        result.fitness_history.reserve(config_.generations);
        std::vector<double> fitnesses(config_.population_size, 0.0);

        for (std::size_t gen = 0; gen < config_.generations; ++gen) {
            for (std::size_t i = 0; i < config_.population_size; ++i) {
                const double f = static_cast<double>(fitness_fn(population_[i]));
                if (!std::isfinite(f)) {
                    throw std::invalid_argument("Fitness function returned non-finite value");
                }
                fitnesses[i] = f;
                if (f > result.best_fitness) {
                    result.best_fitness = f;
                    result.best_genome = population_[i];
                }
            }

            std::vector<std::size_t> order(config_.population_size);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&fitnesses](std::size_t a, std::size_t b) {
                return fitnesses[a] > fitnesses[b];
            });
            result.fitness_history.push_back(fitnesses[order[0]]);

            std::vector<Genome> next_pop;
            next_pop.reserve(config_.population_size);
            for (std::size_t e = 0; e < config_.elitism_count; ++e) {
                next_pop.push_back(population_[order[e]]);
            }

            std::bernoulli_distribution cx_dist(config_.crossover_rate);
            BitFlipMutation mutator{config_.mutation_rate};

            while (next_pop.size() < config_.population_size) {
                const std::size_t i1 = select_parent(fitnesses);
                const std::size_t i2 = select_parent(fitnesses);
                std::pair<Genome, Genome> children = {population_[i1], population_[i2]};
                if (cx_dist(rng_)) {
                    if (config_.crossover == CrossoverMethod::Uniform) {
                        children = UniformCrossover{0.5}(population_[i1], population_[i2], rng_);
                    } else {
                        children = SinglePointCrossover{}(population_[i1], population_[i2], rng_);
                    }
                }
                mutator(children.first, rng_);
                next_pop.push_back(std::move(children.first));
                if (next_pop.size() < config_.population_size) {
                    mutator(children.second, rng_);
                    next_pop.push_back(std::move(children.second));
                }
            }
            population_ = std::move(next_pop);
        }

        for (std::size_t i = 0; i < config_.population_size; ++i) {
            const double f = static_cast<double>(fitness_fn(population_[i]));
            if (!std::isfinite(f)) {
                throw std::invalid_argument("Fitness function returned non-finite value");
            }
            if (f > result.best_fitness) {
                result.best_fitness = f;
                result.best_genome = population_[i];
            }
        }
        result.generations_run = config_.generations;
        return result;
    }

    const std::vector<Genome>& population() const noexcept { return population_; }
    const GAConfig& config() const noexcept { return config_; }

private:
    GAConfig config_;
    std::vector<Genome> population_;
    std::mt19937_64 rng_;

    void init_population() {
        std::bernoulli_distribution dist(0.5);
        population_.assign(config_.population_size, Genome(config_.chromosome_length));
        for (Genome& ind : population_) {
            for (std::uint8_t& bit : ind) {
                bit = dist(rng_) ? 1 : 0;
            }
        }
    }

    std::size_t select_parent(const std::vector<double>& fitnesses) {
        if (config_.selection == SelectionMethod::RouletteWheel) {
            return RouletteWheelSelection{}(fitnesses, rng_);
        }
        return TournamentSelection{config_.tournament_size}(fitnesses, rng_);
    }
};

}
