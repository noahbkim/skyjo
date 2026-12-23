#pragma once

#include "arrays.hpp"
#include "search.hpp"
#include <memory>

namespace skyjo_native {
namespace py = pybind11;

py::array_t<int16_t> packed(const State &s) {
    py::array_t<int16_t> out(kPackedStateSize);
    s.pack(out.mutable_data());
    return out;
}
State checked_state(py::array_t<int16_t, py::array::c_style> p) {
    require_shape(p, {kPackedStateSize}, "packed state");
    auto state = State::unpack(p.data());
    state.validate();
    return state;
}

class Batch {
    Config config;
    int budget;
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<int> waiting;

    void require_idle() const {
        if (!waiting.empty()) {
            throw std::runtime_error(
                "batch evaluation pending; submit before changing slots");
        }
    }

    static size_t checked_slots(int slots, int iterations) {
        if (slots < 1 || iterations < 1) {
            throw std::invalid_argument("positive slots and budget required");
        }
        return size_t(slots);
    }

  public:
    Batch(int slots, py::dict c, int iterations)
        : config(c), budget(iterations), trees(checked_slots(slots, iterations)) {}
    void set(int slot, py::array_t<int16_t, py::array::c_style> state, py::object rng,
             py::object boundary, py::object settlement_samples_per_visit) {
        require_idle();
        auto &tree = trees.at(slot);
        auto root = checked_state(state);
        if (root.countdown == 0) {
            throw std::invalid_argument("search root must be a live decision state");
        }
        if (!boundary.is_none() && !PyCallable_Check(boundary.ptr())) {
            throw std::invalid_argument("boundary evaluator must be callable");
        }
        Config root_config = config;
        if (!settlement_samples_per_visit.is_none()) {
            root_config.settlement_samples_per_visit =
                Config::settlement_count(settlement_samples_per_visit);
        }
        if (root_config.settlement_samples_per_visit > 1 && boundary.is_none()) {
            throw std::invalid_argument("settlement_samples_per_visit > 1 requires a score boundary evaluator");
        }
        tree = std::make_unique<Tree>(root, rng, root_config, budget, std::move(boundary));
    }
    void remove(int slot) {
        require_idle();
        trees.at(slot).reset();
    }
    std::vector<int> done() const {
        std::vector<int> result;
        for (int i = 0; i < int(trees.size()); ++i) {
            if (trees[i] && trees[i]->completed == budget) {
                result.push_back(i);
            }
        }
        return result;
    }
    py::tuple advance() {
        require_idle();
        for (int i = 0; i < int(trees.size()); ++i) {
            if (trees[i] && trees[i]->completed < budget && trees[i]->advance()) {
                waiting.push_back(i);
            }
        }
        int n = int(waiting.size());
        py::array_t<float> spatial({n, 2, 3, 4, 17}), nonspatial({n, kNonspatialSize}),
            masks({n, kActions});
        for (int i = 0; i < n; ++i) {
            trees[waiting[i]]->request_state.encode(
                spatial.mutable_data() + i * kSpatialSize,
                nonspatial.mutable_data() + i * kNonspatialSize,
                masks.mutable_data() + i * kActions);
        }
        return py::make_tuple(spatial, nonspatial, masks);
    }
    py::array_t<int16_t> pending_states() const {
        py::array_t<int16_t> out({int(waiting.size()), kPackedStateSize});
        for (int i = 0; i < int(waiting.size()); ++i) {
            trees[waiting[i]]->request_state.pack(out.mutable_data() +
                                                  i * kPackedStateSize);
        }
        return out;
    }
    std::vector<int> pending_slots() const { return waiting; }
    void submit(py::array_t<float, py::array::c_style> values,
                py::array_t<float, py::array::c_style> policies) {
        if (waiting.empty()) {
            throw std::runtime_error("no pending evaluation");
        }
        require_shape(values, {ssize_t(waiting.size()), 2}, "value");
        require_shape(policies, {ssize_t(waiting.size()), kActions}, "policy");
        // Check the entire payload before mutating any tree. kActions rejected prediction
        // can be corrected and resubmitted without losing or reordering requests.
        for (int i = 0; i < int(waiting.size()); ++i) {
            auto legal = trees[waiting[i]]->request_state.legal();
            double value_sum = 0, policy_sum = 0;
            for (int p = 0; p < 2; ++p) {
                float v = values.data()[2 * i + p];
                if (!std::isfinite(v) || v < 0 || v > 1) {
                    throw std::invalid_argument("value must contain finite probabilities");
                }
                value_sum += v;
            }
            for (int a = 0; a < kActions; ++a) {
                float p = policies.data()[kActions * i + a];
                if (!std::isfinite(p) || p < 0 || (!legal[a] && p > 1e-6f)) {
                    throw std::invalid_argument(
                        "policy must contain finite legal probabilities");
                }
                policy_sum += p;
            }
            if (std::abs(value_sum - 1) > 1e-4 || std::abs(policy_sum - 1) > 1e-4) {
                throw std::invalid_argument(
                    "value and policy probabilities must sum to one");
            }
        }
        for (int i = 0; i < int(waiting.size()); ++i) {
            trees[waiting[i]]->submit(values.data() + 2 * i,
                                      policies.data() + kActions * i);
        }
        waiting.clear();
    }
    py::dict result(int slot) const {
        auto &tree = trees.at(slot);
        if (!tree) {
            throw std::runtime_error("empty search slot");
        }
        return tree->result();
    }
};

} // namespace skyjo_native
