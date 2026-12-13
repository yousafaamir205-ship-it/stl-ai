#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace dataset_loader {

enum class MissingValueStrategy {
    DropRow,
    FillZero,
    FillMean,
    FillMedian,
    FillValue
};

struct CsvOptions {
    char delimiter = ',';
    bool has_header = true;
    MissingValueStrategy missing_strategy = MissingValueStrategy::DropRow;
    double fill_value = 0.0;
    bool trim_whitespace = true;
};

namespace detail {

inline std::string trim_str(const std::string& s) {
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

inline std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline bool is_missing_token(const std::string& token) {
    if (token.empty()) {
        return true;
    }
    const std::string lower = to_lower_ascii(token);
    return lower == "na" || lower == "n/a" || lower == "nan" || lower == "null" || lower == "none";
}

inline bool try_parse_double(const std::string& token, double& out) {
    if (token.empty()) {
        return false;
    }
    char* end_ptr = nullptr;
    const double val = std::strtod(token.c_str(), &end_ptr);
    if (end_ptr == token.c_str() || *end_ptr != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

inline std::vector<std::vector<std::string>> parse_csv_rows(const std::string& content, char delimiter, bool trim_ws) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> current_row;
    std::string field;
    bool in_quotes = false;
    bool field_started = false;

    for (std::size_t i = 0; i < content.size(); ++i) {
        const char c = content[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < content.size() && content[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                field.push_back(c);
            }
        } else {
            if (c == '"' && !field_started) {
                in_quotes = true;
                field_started = true;
            } else if (c == delimiter) {
                current_row.push_back(trim_ws ? trim_str(field) : field);
                field.clear();
                field_started = false;
            } else if (c == '\r' || c == '\n') {
                if (c == '\r' && i + 1 < content.size() && content[i + 1] == '\n') {
                    ++i;
                }
                if (!current_row.empty() || !field.empty() || field_started) {
                    current_row.push_back(trim_ws ? trim_str(field) : field);
                    rows.push_back(std::move(current_row));
                    current_row.clear();
                    field.clear();
                    field_started = false;
                }
            } else {
                field.push_back(c);
                field_started = true;
            }
        }
    }

    if (in_quotes) {
        throw std::invalid_argument("TabularDataset: unterminated quoted field in CSV");
    }
    if (!current_row.empty() || !field.empty() || field_started) {
        current_row.push_back(trim_ws ? trim_str(field) : field);
        rows.push_back(std::move(current_row));
    }
    return rows;
}

}

class TabularDataset {
public:
    TabularDataset() = default;

    explicit TabularDataset(
        std::vector<std::vector<double>> features,
        std::vector<std::string> column_names = {})
        : data_(std::move(features)), column_names_(std::move(column_names)) {
        if (!data_.empty()) {
            const std::size_t n_cols = data_[0].size();
            if (n_cols == 0) {
                throw std::invalid_argument("TabularDataset: columns must be > 0");
            }
            for (const auto& r : data_) {
                if (r.size() != n_cols) {
                    throw std::invalid_argument("TabularDataset: inconsistent row widths");
                }
            }
            if (!column_names_.empty() && column_names_.size() != n_cols) {
                throw std::invalid_argument("TabularDataset: column_names size mismatch");
            }
            if (column_names_.empty()) {
                for (std::size_t j = 0; j < n_cols; ++j) {
                    column_names_.push_back("col_" + std::to_string(j));
                }
            }
        }
    }

    static TabularDataset from_csv_string(const std::string& csv_content, const CsvOptions& options = {}) {
        if (options.missing_strategy == MissingValueStrategy::FillValue && !std::isfinite(options.fill_value)) {
            throw std::invalid_argument("TabularDataset::from_csv_string: fill_value must be finite");
        }
        auto raw_rows = detail::parse_csv_rows(csv_content, options.delimiter, options.trim_whitespace);
        if (raw_rows.empty()) {
            throw std::invalid_argument("TabularDataset::from_csv_string: CSV content is empty");
        }

        std::size_t start_row = 0;
        std::vector<std::string> col_names;
        const std::size_t n_cols = raw_rows[0].size();
        if (n_cols == 0) {
            throw std::invalid_argument("TabularDataset::from_csv_string: zero columns found");
        }

        if (options.has_header) {
            col_names = raw_rows[0];
            start_row = 1;
        } else {
            for (std::size_t j = 0; j < n_cols; ++j) {
                col_names.push_back("col_" + std::to_string(j));
            }
        }

        if (start_row >= raw_rows.size()) {
            throw std::invalid_argument("TabularDataset::from_csv_string: CSV contains header only with no data rows");
        }

        const std::size_t n_data_rows = raw_rows.size() - start_row;
        std::vector<std::vector<double>> parsed(n_data_rows, std::vector<double>(n_cols, 0.0));
        std::vector<std::vector<char>> missing_mask(n_data_rows, std::vector<char>(n_cols, 0));

        for (std::size_t r = 0; r < n_data_rows; ++r) {
            const auto& raw = raw_rows[start_row + r];
            if (raw.size() != n_cols) {
                throw std::invalid_argument("TabularDataset::from_csv_string: inconsistent column count at row " + std::to_string(start_row + r));
            }
            for (std::size_t c = 0; c < n_cols; ++c) {
                if (detail::is_missing_token(raw[c])) {
                    missing_mask[r][c] = 1;
                } else {
                    double val = 0.0;
                    if (!detail::try_parse_double(raw[c], val)) {
                        throw std::invalid_argument("TabularDataset::from_csv_string: non-numeric value '" + raw[c] + "'");
                    }
                    parsed[r][c] = val;
                }
            }
        }

        std::vector<std::vector<double>> final_data;
        if (options.missing_strategy == MissingValueStrategy::DropRow) {
            for (std::size_t r = 0; r < n_data_rows; ++r) {
                bool has_missing = false;
                for (std::size_t c = 0; c < n_cols; ++c) {
                    if (missing_mask[r][c]) {
                        has_missing = true;
                        break;
                    }
                }
                if (!has_missing) {
                    final_data.push_back(std::move(parsed[r]));
                }
            }
        } else {
            std::vector<double> col_fill(n_cols, 0.0);
            if (options.missing_strategy == MissingValueStrategy::FillValue) {
                std::fill(col_fill.begin(), col_fill.end(), options.fill_value);
            } else if (options.missing_strategy == MissingValueStrategy::FillMean ||
                       options.missing_strategy == MissingValueStrategy::FillMedian) {
                for (std::size_t c = 0; c < n_cols; ++c) {
                    std::vector<double> valid_vals;
                    for (std::size_t r = 0; r < n_data_rows; ++r) {
                        if (!missing_mask[r][c]) {
                            valid_vals.push_back(parsed[r][c]);
                        }
                    }
                    if (valid_vals.empty()) {
                        throw std::invalid_argument("TabularDataset::from_csv_string: column '" + col_names[c] + "' has no valid values to impute");
                    }
                    if (options.missing_strategy == MissingValueStrategy::FillMean) {
                        double sum = 0.0;
                        for (double v : valid_vals) {
                            sum += v;
                        }
                        col_fill[c] = sum / static_cast<double>(valid_vals.size());
                    } else {
                        std::sort(valid_vals.begin(), valid_vals.end());
                        const std::size_t m = valid_vals.size();
                        col_fill[c] = (m % 2 == 1)
                            ? valid_vals[m / 2]
                            : 0.5 * (valid_vals[m / 2 - 1] + valid_vals[m / 2]);
                    }
                }
            }

            for (std::size_t r = 0; r < n_data_rows; ++r) {
                for (std::size_t c = 0; c < n_cols; ++c) {
                    if (missing_mask[r][c]) {
                        parsed[r][c] = col_fill[c];
                    }
                }
            }
            final_data = std::move(parsed);
        }

        return TabularDataset(std::move(final_data), std::move(col_names));
    }

    static TabularDataset from_csv_file(const std::string& filepath, const CsvOptions& options = {}) {
        std::ifstream ifs(filepath, std::ios::in | std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("TabularDataset::from_csv_file: failed to open file '" + filepath + "'");
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return from_csv_string(oss.str(), options);
    }

    std::pair<TabularDataset, std::vector<double>> split_target(std::size_t target_col_idx) const {
        if (empty()) {
            throw std::logic_error("TabularDataset::split_target: dataset is empty");
        }
        const std::size_t n_cols = num_cols();
        if (n_cols < 2) {
            throw std::invalid_argument("TabularDataset::split_target: dataset must have at least 2 columns");
        }
        if (target_col_idx >= n_cols) {
            throw std::out_of_range("TabularDataset::split_target: target column index out of range");
        }

        std::vector<std::vector<double>> features(data_.size());
        std::vector<double> targets(data_.size());
        for (std::size_t r = 0; r < data_.size(); ++r) {
            features[r].reserve(n_cols - 1);
            for (std::size_t c = 0; c < n_cols; ++c) {
                if (c == target_col_idx) {
                    targets[r] = data_[r][c];
                } else {
                    features[r].push_back(data_[r][c]);
                }
            }
        }

        std::vector<std::string> feat_names;
        feat_names.reserve(n_cols - 1);
        for (std::size_t c = 0; c < n_cols; ++c) {
            if (c != target_col_idx) {
                feat_names.push_back(column_names_[c]);
            }
        }

        return {TabularDataset(std::move(features), std::move(feat_names)), std::move(targets)};
    }

    std::pair<TabularDataset, std::vector<double>> split_target(const std::string& target_col_name) const {
        for (std::size_t c = 0; c < column_names_.size(); ++c) {
            if (column_names_[c] == target_col_name) {
                return split_target(c);
            }
        }
        throw std::invalid_argument("TabularDataset::split_target: column '" + target_col_name + "' not found");
    }

    std::size_t num_rows() const { return data_.size(); }
    std::size_t num_cols() const { return data_.empty() ? column_names_.size() : data_[0].size(); }
    bool empty() const { return data_.empty(); }
    const std::vector<std::string>& column_names() const { return column_names_; }
    const std::vector<std::vector<double>>& data() const { return data_; }

    const std::vector<double>& row(std::size_t idx) const {
        if (idx >= data_.size()) {
            throw std::out_of_range("TabularDataset::row: row index out of range");
        }
        return data_[idx];
    }

    std::vector<double> column(std::size_t col_idx) const {
        if (empty() || col_idx >= num_cols()) {
            throw std::out_of_range("TabularDataset::column: column index out of range");
        }
        std::vector<double> out(data_.size());
        for (std::size_t r = 0; r < data_.size(); ++r) {
            out[r] = data_[r][col_idx];
        }
        return out;
    }

private:
    std::vector<std::vector<double>> data_;
    std::vector<std::string> column_names_;
};

template <typename XType, typename YType>
struct Batch {
    std::vector<XType> features;
    std::vector<YType> targets;

    std::size_t size() const { return features.size(); }
};

template <typename XType, typename YType>
class MiniBatchDataLoader {
public:
    class Iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = Batch<XType, YType>;
        using difference_type = std::ptrdiff_t;
        using pointer = const value_type*;
        using reference = const value_type&;

        Iterator(const MiniBatchDataLoader* loader, std::size_t batch_idx)
            : loader_(loader), batch_idx_(batch_idx) {
            load_current_batch();
        }

        reference operator*() const { return current_batch_; }
        pointer operator->() const { return &current_batch_; }

        Iterator& operator++() {
            ++batch_idx_;
            load_current_batch();
            return *this;
        }

        Iterator operator++(int) {
            Iterator tmp = *this;
            ++(*this);
            return tmp;
        }

        bool operator==(const Iterator& other) const {
            return loader_ == other.loader_ && batch_idx_ == other.batch_idx_;
        }

        bool operator!=(const Iterator& other) const {
            return !(*this == other);
        }

    private:
        void load_current_batch() {
            current_batch_.features.clear();
            current_batch_.targets.clear();
            if (loader_ == nullptr || batch_idx_ >= loader_->num_batches()) {
                return;
            }
            const std::size_t start = batch_idx_ * loader_->batch_size_;
            const std::size_t end = std::min(start + loader_->batch_size_, loader_->num_samples());
            current_batch_.features.reserve(end - start);
            current_batch_.targets.reserve(end - start);
            for (std::size_t i = start; i < end; ++i) {
                const std::size_t sample_idx = loader_->indices_[i];
                current_batch_.features.push_back(loader_->features_[sample_idx]);
                current_batch_.targets.push_back(loader_->targets_[sample_idx]);
            }
        }

        const MiniBatchDataLoader* loader_;
        std::size_t batch_idx_;
        value_type current_batch_;
    };

    MiniBatchDataLoader(
        std::vector<XType> features,
        std::vector<YType> targets,
        std::size_t batch_size,
        bool shuffle = true,
        bool drop_last = false,
        unsigned int seed = 42)
        : features_(std::move(features)),
          targets_(std::move(targets)),
          batch_size_(batch_size),
          shuffle_(shuffle),
          drop_last_(drop_last),
          rng_(seed) {
        if (features_.size() != targets_.size()) {
            throw std::invalid_argument("MiniBatchDataLoader: features and targets size mismatch");
        }
        if (batch_size_ == 0) {
            throw std::invalid_argument("MiniBatchDataLoader: batch_size must be > 0");
        }
        indices_.resize(features_.size());
        for (std::size_t i = 0; i < indices_.size(); ++i) {
            indices_[i] = i;
        }
    }

    Iterator begin() {
        if (shuffle_ && !indices_.empty()) {
            std::shuffle(indices_.begin(), indices_.end(), rng_);
        }
        return Iterator(this, 0);
    }

    Iterator end() {
        return Iterator(this, num_batches());
    }

    std::size_t num_samples() const { return features_.size(); }
    std::size_t batch_size() const { return batch_size_; }
    bool shuffle() const { return shuffle_; }
    bool drop_last() const { return drop_last_; }

    std::size_t num_batches() const {
        if (features_.empty()) {
            return 0;
        }
        if (drop_last_) {
            return features_.size() / batch_size_;
        }
        return (features_.size() + batch_size_ - 1) / batch_size_;
    }

private:
    std::vector<XType> features_;
    std::vector<YType> targets_;
    std::size_t batch_size_;
    bool shuffle_;
    bool drop_last_;
    std::vector<std::size_t> indices_;
    std::mt19937 rng_;
};

inline MiniBatchDataLoader<std::vector<double>, double> make_tabular_loader(
    const TabularDataset& dataset,
    std::size_t target_col_idx,
    std::size_t batch_size,
    bool shuffle = true,
    bool drop_last = false,
    unsigned int seed = 42) {
    auto split = dataset.split_target(target_col_idx);
    return MiniBatchDataLoader<std::vector<double>, double>(
        split.first.data(),
        std::move(split.second),
        batch_size,
        shuffle,
        drop_last,
        seed);
}

}
}
