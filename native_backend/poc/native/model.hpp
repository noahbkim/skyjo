#pragma once

#include "arrays.hpp"
#include "state.hpp"
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <vector>
// Specialized inference for the existing equivariant networks, with identical
// learned weights, features, attention, heads and policy normalization.
// macOS: Accelerate; Linux: any CBLAS implementation (e.g. OpenBLAS).
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <set>
#include <string>
#include <unordered_map>

namespace skyjo_native {

struct Matrix {
    int rows, cols;
    std::vector<float> x;
    Matrix(int r, int c) : rows(r), cols(c), x(size_t(r) * c) {}
    float *row(int r) { return x.data() + size_t(r) * cols; }
    const float *row(int r) const { return x.data() + size_t(r) * cols; }
};
struct Parameter {
    std::vector<float> x;
    std::vector<ssize_t> shape;
};

class Model {
    int width, global_width, heads;
    bool rich, board_refine, group_policy;
    std::unordered_map<std::string, Parameter> params;
    const Parameter &param(const std::string &name) const { return params.at(name); }

    // kActions complete schema check belongs at export time, not in hot BLAS calls.
    // Reject extra weights as well as missing ones: an ignored new layer would
    // otherwise look like a successfully accelerated architecture experiment.
    void validate_parameters() const {
        std::set<std::string> expected;
        auto shape = [&](const std::string &name, std::initializer_list<ssize_t> dims) {
            expected.insert(name);
            auto it = params.find(name);
            if (it == params.end() || it->second.shape != std::vector<ssize_t>(dims)) {
                throw std::invalid_argument("model parameter shape mismatch: " + name);
            }
        };
        auto affine = [&](const std::string &name, int in, int out, bool bias = true) {
            shape(name + ".weight", {out, in});
            if (bias) {
                shape(name + ".bias", {out});
            }
        };
        auto layernorm = [&](const std::string &name) {
            shape(name + ".weight", {width});
            shape(name + ".bias", {width});
        };
        shape("column_summary_token", {1, 1, width});
        affine("card_embedder", 17, width, false);
        affine("non_spatial_embedder", kNonspatialSize, width, false);
        for (int i = 0; i < 4; ++i) {
            std::string name = i < 3 ? "card_within_column_attention." + std::to_string(i)
                                     : "column_within_board_attention";
            layernorm(name + ".norm1");
            shape(name + ".self_attn.in_proj_weight", {3 * width, width});
            shape(name + ".self_attn.in_proj_bias", {3 * width});
            affine(name + ".self_attn.out_proj", width, width);
            if (rich) {
                layernorm(name + ".norm2");
                affine(name + ".mlp.0", width, 4 * width);
                affine(name + ".mlp.3", 4 * width, width);
            }
        }
        if (board_refine) {
            layernorm("board_refinement.mlp.0");
            affine("board_refinement.mlp.1", width, 8 * width);
            affine("board_refinement.mlp.3", 8 * width, width);
        }
        affine("global_state_embedder.0", 3 * width, global_width);
        affine("global_state_embedder.2", global_width, global_width);
        affine("value_tail.mlp.0", global_width, 2);
        affine("policy_tail.non_positional_logits_mlp.0", global_width, 4);
        affine("policy_tail.positional_logits_mlp.0", 2 * width + global_width,
               rich ? 112 : width);
        affine("policy_tail.positional_logits_mlp.2", rich ? 112 : width, rich ? 32 : 2);
        if (rich) {
            affine("policy_tail.positional_logits_mlp.4", 32, 2);
        }
        for (const auto &entry : params) {
            if (!expected.count(entry.first)) {
                throw std::invalid_argument("unexpected model parameter: " + entry.first);
            }
        }
    }
    Matrix linear(const Matrix &input, const std::string &name, bool bias = true) const {
        const auto &w = param(name + ".weight");
        int out = int(w.shape[0]);
        Matrix result(input.rows, out);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, input.rows, out, input.cols,
                    1.f, input.x.data(), input.cols, w.x.data(), input.cols, 0.f,
                    result.x.data(), out);
        if (bias) {
            const auto &b = param(name + ".bias").x;
            for (int r = 0; r < input.rows; ++r) {
                for (int c = 0; c < out; ++c) {
                    result.row(r)[c] += b[c];
                }
            }
        }
        return result;
    }
    Matrix norm(const Matrix &input, const std::string &name) const {
        const auto &w = param(name + ".weight").x, &b = param(name + ".bias").x;
        Matrix result(input.rows, input.cols);
        for (int r = 0; r < input.rows; ++r) {
            const float *x = input.row(r);
            float *y = result.row(r);
            double sum = 0., square = 0.;
            for (int c = 0; c < input.cols; ++c) {
                sum += x[c];
            }
            float mean = float(sum / input.cols);
            for (int c = 0; c < input.cols; ++c) {
                double d = double(x[c]) - mean;
                square += d * d;
            }
            float scale = 1.f / std::sqrt(float(square / input.cols) + 1e-5f);
            for (int c = 0; c < input.cols; ++c) {
                y[c] = (x[c] - mean) * scale * w[c] + b[c];
            }
        }
        return result;
    }
    static void relu(Matrix &a) {
        for (float &x : a.x) {
            x = std::max(x, 0.f);
        }
    }
    static void residual(Matrix &a, const Matrix &b) {
        for (size_t i = 0; i < a.x.size(); ++i) {
            a.x[i] += b.x[i];
        }
    }
    Matrix attention(const Matrix &input, int length, const std::string &name,
                     const std::vector<int> &output_rows = {}) const {
        auto normalized = norm(input, name + ".norm1");
        const auto &w = param(name + ".self_attn.in_proj_weight");
        const auto &bias = param(name + ".self_attn.in_proj_bias").x;
        Matrix qkv(input.rows, 3 * width);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, input.rows, 3 * width, width,
                    1.f, normalized.x.data(), width, w.x.data(), width, 0.f, qkv.x.data(),
                    3 * width);
        for (int r = 0; r < input.rows; ++r) {
            for (int c = 0; c < 3 * width; ++c) {
                qkv.row(r)[c] += bias[c];
            }
        }
        Matrix attended(output_rows.empty() ? input.rows : int(output_rows.size()), width);
        int d = width / heads;
        float scale = 1.f / std::sqrt(float(d));
        for (int i = 0; i < attended.rows; ++i) {
            int source = output_rows.empty() ? i : output_rows[i];
            int base = (source / length) * length;
            for (int h = 0; h < heads; ++h) {
                const float *q = qkv.row(source) + h * d;
                float scores[5], best = -std::numeric_limits<float>::infinity(),
                                 total = 0;
                for (int j = 0; j < length; ++j) {
                    const float *k = qkv.row(base + j) + width + h * d;
                    float dot = 0;
                    for (int c = 0; c < d; ++c) {
                        dot += (q[c] * scale) * k[c];
                    }
                    scores[j] = dot;
                    best = std::max(best, dot);
                }
                for (int j = 0; j < length; ++j) {
                    scores[j] = std::exp(scores[j] - best);
                    total += scores[j];
                }
                for (int j = 0; j < length; ++j) {
                    scores[j] /= total;
                }
                float *out = attended.row(i) + h * d;
                for (int j = 0; j < length; ++j) {
                    const float *v = qkv.row(base + j) + 2 * width + h * d;
                    for (int c = 0; c < d; ++c) {
                        out[c] += scores[j] * v[c];
                    }
                }
            }
        }
        auto projected = linear(attended, name + ".self_attn.out_proj");
        if (output_rows.empty()) {
            residual(projected, input);
        } else {
            for (int i = 0; i < projected.rows; ++i) {
                for (int e = 0; e < width; ++e) {
                    projected.row(i)[e] += input.row(output_rows[i])[e];
                }
            }
        }
        if (rich) {
            auto hidden = linear(norm(projected, name + ".norm2"), name + ".mlp.0");
            relu(hidden);
            auto output = linear(hidden, name + ".mlp.3");
            residual(projected, output);
        }
        return projected;
    }

    // The last column-attention block only feeds the eight column summaries and
    // the acting player's legal card logits. Earlier blocks still need all tokens
    // as keys and values for subsequent attention.
    static std::vector<int> legal_output_rows(
        const std::vector<std::array<int, kActions>> &masks) {
        std::vector<int> rows;
        for (int b = 0; b < int(masks.size()); ++b) {
            for (int column = 0; column < 8; ++column) {
                int summary = (b * 8 + column) * 5;
                rows.push_back(summary);
                if (column >= 4) {
                    continue;
                }
                for (int row = 0; row < 3; ++row) {
                    int cell = row * 4 + column;
                    if (masks[b][4 + cell] || masks[b][16 + cell]) {
                        rows.push_back(summary + 2 + row);
                    }
                }
            }
        }
        return rows;
    }

    Matrix card_features(const Matrix &nse, const std::vector<State> &boards,
                         const std::vector<int> &final_rows) const {
        int batch = nse.rows;
        Matrix tokens(batch * 8 * 5, width);
        const auto &card = param("card_embedder.weight").x,
                   &cls = param("column_summary_token").x;
        for (int b = 0; b < batch; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int c = 0; c < 4; ++c) {
                    int base = ((b * 2 + p) * 4 + c) * 5;
                    std::copy(cls.begin(), cls.end(), tokens.row(base));
                    std::copy(nse.row(b), nse.row(b) + width, tokens.row(base + 1));
                    for (int r = 0; r < 3; ++r) {
                        int index = boards[b].board[p * 12 + r * 4 + c];
                        for (int e = 0; e < width; ++e) {
                            tokens.row(base + 2 + r)[e] = card[e * 17 + index];
                        }
                    }
                }
            }
        }
        for (int block = 0; block < 2; ++block) {
            tokens = attention(tokens, 5,
                               "card_within_column_attention." + std::to_string(block));
        }
        auto final = attention(tokens, 5, "card_within_column_attention.2", final_rows);
        if (final_rows.empty()) {
            return final;
        }
        for (int i = 0; i < final.rows; ++i) {
            std::copy_n(final.row(i), width, tokens.row(final_rows[i]));
        }
        return tokens;
    }

    Matrix column_features(const Matrix &tokens, int batch) const {
        Matrix columns(batch * 8, width);
        for (int i = 0; i < batch * 8; ++i) {
            std::copy(tokens.row(i * 5), tokens.row(i * 5) + width, columns.row(i));
        }
        columns = attention(columns, 4, "column_within_board_attention");
        if (board_refine) {
            auto hidden =
                linear(norm(columns, "board_refinement.mlp.0"), "board_refinement.mlp.1");
            relu(hidden);
            auto out = linear(hidden, "board_refinement.mlp.3");
            residual(columns, out);
        }
        return columns;
    }

    Matrix global_features(const Matrix &columns, const Matrix &nse) const {
        int batch = nse.rows;
        Matrix global_in(batch, 3 * width);
        for (int b = 0; b < batch; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int c = 0; c < 4; ++c) {
                    for (int e = 0; e < width; ++e) {
                        global_in.row(b)[p * width + e] +=
                            columns.row(b * 8 + p * 4 + c)[e];
                    }
                }
            }
            std::copy(nse.row(b), nse.row(b) + width, global_in.row(b) + 2 * width);
        }
        auto global = linear(global_in, "global_state_embedder.0");
        relu(global);
        global = linear(global, "global_state_embedder.2");
        return global;
    }

    Matrix position_logits(const Matrix &tokens, const Matrix &columns,
                           const Matrix &global) const {
        int batch = global.rows;
        Matrix pos_in(batch * 12, 2 * width + global_width);
        for (int b = 0; b < batch; ++b) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    float *out = pos_in.row(b * 12 + r * 4 + c);
                    std::copy(tokens.row((b * 8 + c) * 5 + 2 + r),
                              tokens.row((b * 8 + c) * 5 + 2 + r) + width, out);
                    std::copy(columns.row(b * 8 + c), columns.row(b * 8 + c) + width,
                              out + width);
                    std::copy(global.row(b), global.row(b) + global_width, out + 2 * width);
                }
            }
        }
        auto pos = linear(pos_in, "policy_tail.positional_logits_mlp.0");
        relu(pos);
        pos = linear(pos, "policy_tail.positional_logits_mlp.2");
        if (rich) {
            relu(pos);
            pos = linear(pos, "policy_tail.positional_logits_mlp.4");
        }
        return pos;
    }

    py::tuple probabilities(const std::vector<State> &boards,
                            const std::vector<std::array<int, kActions>> &masks,
                            const Matrix &value_logits, const Matrix &nonpos,
                            const Matrix &pos) const {
        int batch = value_logits.rows;
        py::array_t<float> values({batch, 2}), policies({batch, 28});
        for (int b = 0; b < batch; ++b) {
            float maximum = std::max(value_logits.row(b)[0], value_logits.row(b)[1]);
            float v0 = std::exp(value_logits.row(b)[0] - maximum),
                  v1 = std::exp(value_logits.row(b)[1] - maximum);
            values.mutable_data()[b * 2] = v0 / (v0 + v1);
            values.mutable_data()[b * 2 + 1] = v1 / (v0 + v1);
            Groups groups(boards[b], group_policy, masks[b]);

            float logits[28], pooled[28]{}, weights[28]{},
                best = -std::numeric_limits<float>::infinity(), total = 0;
            for (int a = 0; a < 4; ++a) {
                logits[a] = nonpos.row(b)[a];
            }
            for (int i = 0; i < 12; ++i) {
                logits[4 + i] = pos.row(b * 12 + i)[0];
                logits[16 + i] = pos.row(b * 12 + i)[1];
            }
            for (int a = 0; a < kActions; ++a) {
                if (groups.group[a] >= 0) {
                    pooled[groups.group[a]] += logits[a];
                }
            }
            for (int g = 0; g < groups.count; ++g) {
                pooled[g] /= groups.size[g];
                best = std::max(best, pooled[g]);
            }
            for (int g = 0; g < groups.count; ++g) {
                weights[g] = std::exp(pooled[g] - best);
                total += weights[g];
            }
            for (int a = 0; a < kActions; ++a) {
                int g = groups.group[a];
                policies.mutable_data()[b * 28 + a] =
                    g < 0 ? 0.f : weights[g] / total / groups.size[g];
            }
        }
        return py::make_tuple(values, policies);
    }

  public:
    Model(py::dict weights, int e, int g, int h, bool r, bool b, bool groups)
        : width(e), global_width(g), heads(h), rich(r), board_refine(b),
          group_policy(groups) {
        if (width < 1 || heads < 1 || width % heads || global_width < 1 ||
            (board_refine && !rich)) {
            throw std::invalid_argument("invalid model dimensions");
        }
        for (auto item : weights) {
            if (!py::array_t<float, py::array::c_style>::check_(item.second)) {
                throw std::invalid_argument(
                    "model parameters must be contiguous float32 arrays");
            }
            auto a = py::cast<py::array_t<float, py::array::c_style>>(item.second);
            Parameter p;
            p.x.assign(a.data(), a.data() + a.size());
            if (!std::all_of(p.x.begin(), p.x.end(),
                             [](float x) { return std::isfinite(x); })) {
                throw std::invalid_argument("model parameters must be finite");
            }
            for (int i = 0; i < a.ndim(); ++i) {
                p.shape.push_back(a.shape(i));
            }
            params.emplace(py::cast<std::string>(item.first), std::move(p));
        }
        validate_parameters();
    }
    py::tuple evaluate(py::array_t<float, py::array::c_style> spatial,
                       py::array_t<float, py::array::c_style> nonspatial,
                       py::array_t<float, py::array::c_style> mask, bool legal_outputs_only) const {
        if (spatial.ndim() != 5) {
            throw std::invalid_argument("spatial shape must be (batch,2,3,4,17)");
        }
        int batch = int(spatial.shape(0));
        require_shape(spatial, {batch, 2, 3, 4, 17}, "spatial");
        require_shape(nonspatial, {batch, kNonspatialSize}, "nonspatial");
        require_shape(mask, {batch, kActions}, "mask");
        if (batch == 0) {
            return py::make_tuple(py::array_t<float>(py::array::ShapeContainer{0, 2}),
                                  py::array_t<float>(py::array::ShapeContainer{0, kActions}));
        }
        std::vector<State> boards(batch);
        std::vector<std::array<int, kActions>> masks(batch);
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < 24; ++i) {
                const float *onehot = spatial.data() + b * kSpatialSize + i * 17;
                int ones = 0;
                for (int c = 0; c < 17; ++c) {
                    if (onehot[c] == 1) {
                        ++ones;
                        boards[b].board[i] = c;
                    } else if (onehot[c] != 0) {
                        throw std::invalid_argument("spatial cards must be one-hot");
                    }
                }
                if (ones != 1) {
                    throw std::invalid_argument("spatial cards must be one-hot");
                }
            }
            int legal = 0;
            for (int a = 0; a < kActions; ++a) {
                float value = mask.data()[b * kActions + a];
                if (value != 0 && value != 1) {
                    throw std::invalid_argument("action mask must be binary");
                }
                legal += masks[b][a] = int(value);
            }
            if (!legal) {
                throw std::invalid_argument("action mask needs a legal action");
            }
        }
        if (!std::all_of(nonspatial.data(), nonspatial.data() + nonspatial.size(),
                         [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("nonspatial features must be finite");
        }
        Matrix ns(batch, 69);
        std::copy(nonspatial.data(), nonspatial.data() + nonspatial.size(), ns.x.begin());
        auto nse = linear(ns, "non_spatial_embedder", false);
        auto final_rows = legal_outputs_only ? legal_output_rows(masks) : std::vector<int>{};
        auto tokens = card_features(nse, boards, final_rows);
        auto columns = column_features(tokens, batch);
        auto global = global_features(columns, nse);
        auto value_logits = linear(global, "value_tail.mlp.0");
        auto nonpos = linear(global, "policy_tail.non_positional_logits_mlp.0");
        // A summary-only pass has no positional actions. Those logits are masked.
        bool summary_only = final_rows.size() == size_t(batch) * 8;
        auto pos = summary_only ? Matrix(batch * 12, 2) : position_logits(tokens, columns, global);
        return probabilities(boards, masks, value_logits, nonpos, pos);
    }
};

} // namespace skyjo_native
