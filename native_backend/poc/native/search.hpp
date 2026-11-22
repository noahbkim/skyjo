#pragma once

#include "state.hpp"
#include <cmath>
#include <deque>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <set>
#include <vector>

namespace skyjo_native {
namespace py = pybind11;

struct Config {
    double cpuct = 1., fpu = 0., epsilon = .25, alpha = 0.;
    bool merge = true, group_noise = false, uniform = false;
    explicit Config(py::dict d) {
        const std::set<std::string> keys = {"c_puct",
                                            "fpu_reduction",
                                            "dirichlet_epsilon",
                                            "dirichlet_alpha",
                                            "merge_symmetric_actions",
                                            "group_root_noise",
                                            "uniform_group_priors"};
        for (auto item : d) {
            if (!keys.count(py::cast<std::string>(item.first))) {
                throw std::invalid_argument("unknown native search option: " +
                                            py::cast<std::string>(item.first));
            }
        }
        if (d.size() != keys.size()) {
            throw std::invalid_argument("missing native search options");
        }
        cpuct = py::cast<double>(d["c_puct"]);
        fpu = py::cast<double>(d["fpu_reduction"]);
        epsilon = py::cast<double>(d["dirichlet_epsilon"]);
        alpha =
            d["dirichlet_alpha"].is_none() ? 0. : py::cast<double>(d["dirichlet_alpha"]);
        merge = py::cast<bool>(d["merge_symmetric_actions"]);
        group_noise = py::cast<bool>(d["group_root_noise"]);
        uniform = py::cast<bool>(d["uniform_group_priors"]);
        if (!std::isfinite(cpuct) || cpuct <= 0 || !std::isfinite(fpu) || fpu < 0 ||
            !std::isfinite(epsilon) || epsilon < 0 || epsilon > 1 ||
            !std::isfinite(alpha) || (!d["dirichlet_alpha"].is_none() && alpha <= 0)) {
            throw std::invalid_argument("invalid native search exploration parameters");
        }
    }
};

enum Kind { DECISION, CHANCE, BOUNDARY };
struct Node {
    Kind kind;
    State state;
    int action = -1, visits = 0, samples = 0;
    bool expanded = false, cached = false;
    std::array<double, 2> value{}, model{};
    std::array<float, 2> sample_total{};
    Groups groups;
    std::array<double, kActions> priors{};
    std::array<int, kActions> children;
    std::array<int, 15> outcome_child, weights{};
    std::vector<int> outcome_order;
    int weight_total = 0;
    State completed;
    Node(Kind k, const State &s, int a, bool merge)
        : kind(k), state(s), action(a), groups(s, merge) {
        children.fill(-1);
        outcome_child.fill(-1);
    }
};
struct RecyclingRisk {};

class Tree {
  public:
    Random rng;
    Config config;
    State root_state, request_state;
    int budget, completed = 0, pending = -1, restarts = 0;
    bool merge;
    py::object saved_rng;
    std::deque<Node> nodes;
    std::vector<int> path;
    Tree(State state, py::object random, const Config &c, int iterations)
        : rng(random), config(c), root_state(state), budget(iterations),
          merge(c.merge && state.slack() >= 1) {
        saved_rng = py::module_::import("copy").attr("deepcopy")(
            rng.owner.attr("bit_generator").attr("state"));
        nodes.emplace_back(DECISION, state, -1, merge);
    }
    int create(Kind kind, const State &s, int action) {
        int id = int(nodes.size());
        nodes.emplace_back(kind, s, action, merge);
        return id;
    }
    void expand(int id, const float *value, const float *policy) {
        Node &n = nodes[id];
        if (merge && n.state.slack() < 1) {
            throw RecyclingRisk{};
        }
        n.expanded = true;
        for (int p = 0; p < 2; ++p) {
            n.value[p] = n.model[p] = value[(p - n.state.player() + 2) % 2];
        }
        for (int a = 0; a < kActions; ++a) {
            if (n.groups.group[a] >= 0) {
                n.priors[n.groups.group[a]] += policy[a];
            }
        }
        if (config.uniform) {
            for (int g = 0; g < n.groups.count; ++g) {
                n.priors[g] = 1. / n.groups.count;
            }
        }
        if (id == 0 && config.epsilon) {
            Groups noise_groups(n.state, config.group_noise ? merge : false);
            py::array_t<double> alphas(noise_groups.count);
            std::fill(alphas.mutable_data(), alphas.mutable_data() + noise_groups.count,
                      config.alpha ? config.alpha : 10. / noise_groups.count);
            auto noise = py::cast<py::array_t<double>>(rng.owner.attr("dirichlet")(alphas));
            std::array<double, kActions> aggregated{};
            for (int a = 0; a < kActions; ++a) {
                if (n.groups.group[a] >= 0) {
                    int ng = noise_groups.group[a];
                    float distributed = float(noise.data()[ng] / noise_groups.size[ng]);
                    aggregated[n.groups.group[a]] += distributed;
                }
            }
            for (int g = 0; g < n.groups.count; ++g) {
                n.priors[g] =
                    (1 - config.epsilon) * n.priors[g] + config.epsilon * aggregated[g];
            }
        }
    }
    int select(Node &n) {
        double best = -std::numeric_limits<double>::infinity();
        std::array<double, kActions> scores{};
        double scale = config.cpuct * std::sqrt(n.visits + 1.);
        for (int g = 0; g < n.groups.count; ++g) {
            int id = n.children[g];
            double q = id < 0 ? n.value[n.state.player()] - config.fpu
                              : nodes[id].value[n.state.player()];
            int visits = id < 0 ? 0 : nodes[id].visits;
            scores[g] = q + scale * n.priors[g] / (visits + 1.);
            best = std::max(best, scores[g]);
        }
        std::array<int, kActions> ties{};
        int count = 0;
        for (int g = 0; g < n.groups.count; ++g) {
            if (std::abs(scores[g] - best) < 1e-5) {
                ties[count++] = g;
            }
        }
        if (count == 0) {
            throw std::runtime_error("nonfinite PUCT scores");
        }
        int g = ties[count == 1 ? 0 : rng.integer(count)];
        if (n.children[g] < 0) {
            int a = n.groups.rep[g];
            if (n.state.countdown == 1) {
                n.children[g] = create(BOUNDARY, n.state, a);
            } else if (n.state.random_action(a)) {
                n.children[g] = create(CHANCE, n.state, a);
            } else {
                n.children[g] = create(DECISION, n.state.apply(a, rng), a);
            }
        }
        return n.children[g];
    }
    int outcome(Node &n) {
        State prepared = n.state;
        // Ordinary chance actions consume exactly one card. Its identity is a
        // collision-free outcome key, unlike hashing full one-hot state arrays.
        int card = prepared.sample(rng);
        prepared.pending = card;
        if (n.outcome_child[card] < 0) {
            n.outcome_child[card] =
                create(DECISION, prepared.apply(n.action, rng), n.action);
            n.outcome_order.push_back(card);
        }
        ++n.weights[card];
        ++n.weight_total;
        n.expanded = true;
        return n.outcome_child[card];
    }
    void backup() {
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            Node &n = nodes[*it];
            ++n.visits;
            if (n.kind == DECISION) {
                std::array<double, 2> total{};
                int visits = 0;
                for (int g = 0; g < n.groups.count; ++g) {
                    if (n.children[g] >= 0) {
                        const Node &child = nodes[n.children[g]];
                        visits += child.visits;
                        for (int p = 0; p < 2; ++p) {
                            total[p] += child.visits * child.value[p];
                        }
                    }
                }
                for (int p = 0; p < 2; ++p) {
                    n.value[p] = (n.model[p] + total[p]) / (1 + visits);
                }
            } else if (n.kind == CHANCE) {
                std::array<float, 2> total{};
                for (int card : n.outcome_order) {
                    const Node &child = nodes[n.outcome_child[card]];
                    for (int p = 0; p < 2; ++p) {
                        total[p] =
                            float(double(total[p]) + n.weights[card] * child.value[p]);
                    }
                }
                for (int p = 0; p < 2; ++p) {
                    n.value[p] = total[p] / float(n.weight_total);
                }
            }
        }
        ++completed;
    }
    void boundary_sample(Node &n, const std::array<float, 2> &value) {
        ++n.samples;
        n.expanded = true;
        for (int p = 0; p < 2; ++p) {
            n.sample_total[p] += value[p];
            n.value[p] = n.sample_total[p] / float(n.samples);
        }
    }
    bool advance() {
        if (pending >= 0) {
            throw std::runtime_error("submit pending evaluation first");
        }
        if (!nodes[0].expanded) {
            pending = 0;
            request_state = root_state;
            return true;
        }
        while (completed < budget) {
            path.clear();
            int id = 0;
            while (true) {
                path.push_back(id);
                Node &n = nodes[id];
                if (n.kind == BOUNDARY) {
                    if (n.cached && n.completed.game_over() && n.samples) {
                        backup();
                        break;
                    }
                    State end;
                    if (n.cached) {
                        end = n.completed;
                    } else {
                        end = n.state.apply(n.action, rng);
                        if (n.state.hidden() == 0 && !n.state.random_action(n.action)) {
                            n.completed = end;
                            n.cached = true;
                        }
                    }
                    if (end.game_over()) {
                        boundary_sample(n, end.terminal_value());
                        backup();
                        break;
                    }
                    request_state = end.next_round(rng);
                    pending = id;
                    return true;
                }
                if (n.kind == CHANCE) {
                    id = outcome(n);
                    continue;
                }
                if (!n.expanded) {
                    request_state = n.state;
                    pending = id;
                    return true;
                }
                id = select(n);
            }
        }
        return false;
    }
    void submit(const float *values, const float *policy) {
        int id = pending;
        if (id < 0) {
            throw std::runtime_error("no pending evaluation");
        }
        pending = -1;
        Node &n = nodes[id];
        if (n.kind == BOUNDARY) {
            int p = request_state.player();
            boundary_sample(n, {values[p], values[1 - p]});
            backup();
        } else {
            try {
                expand(id, values, policy);
            } catch (const RecyclingRisk &) {
                rng.owner.attr("bit_generator").attr("state") = saved_rng;
                merge = false;
                completed = 0;
                ++restarts;
                nodes.clear();
                path.clear();
                nodes.emplace_back(DECISION, root_state, -1, false);
                return;
            }
            if (id != 0) {
                backup();
            }
        }
    }
    py::dict result() const {
        if (completed != budget) {
            throw std::runtime_error("search not complete");
        }
        const Node &n = nodes[0];
        py::array_t<int64_t> visits(kActions);
        py::array_t<double> values({kActions, 2});
        py::array_t<double> priors(kActions);
        py::array_t<float> target(kActions);
        std::fill(visits.mutable_data(), visits.mutable_data() + kActions, 0);
        std::fill(values.mutable_data(), values.mutable_data() + 2 * kActions, 0.);
        std::fill(priors.mutable_data(), priors.mutable_data() + kActions, 0.);
        std::fill(target.mutable_data(), target.mutable_data() + kActions, 0.f);
        for (int g = 0; g < n.groups.count; ++g) {
            int a = n.groups.rep[g], id = n.children[g];
            priors.mutable_data()[a] = n.priors[g];
            if (id >= 0) {
                const Node &child = nodes[id];
                visits.mutable_data()[a] = child.visits;
                for (int p = 0; p < 2; ++p) {
                    values.mutable_data()[2 * a + p] = child.value[p];
                }
                for (int j = 0; j < kActions; ++j) {
                    if (n.groups.group[j] == g) {
                        target.mutable_data()[j] =
                            float(double(child.visits) / budget / n.groups.size[g]);
                    }
                }
            }
        }
        py::dict d;
        d["visits"] = visits;
        d["values"] = values;
        d["priors"] = priors;
        d["value"] = n.value;
        d["target"] = target;
        d["groups"] = n.groups.group;
        d["nodes"] = nodes.size();
        d["restarts"] = restarts;
        return d;
    }
};

} // namespace skyjo_native
