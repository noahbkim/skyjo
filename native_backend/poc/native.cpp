// Python boundary for the compiled CPU backend. No fast-math: search ties
// depend on small floating-point differences. See ../README.md for the build and contract checks.
#include "native/batch.hpp"
#include "native/model.hpp"

using namespace skyjo_native;

PYBIND11_MODULE(_native, m) {
    m.attr("source_digest") = SKYJO_SOURCE_DIGEST;
    // A process can use both the checkout-local experiment build and the cached UI build.
    py::class_<SmoothScoreSurface>(m, "SmoothScoreSurface", py::module_local())
        .def(py::init<std::array<double, 5>>())
        .def("__call__", &SmoothScoreSurface::operator());
    py::class_<Model>(m, "Model", py::module_local())
        .def(py::init<py::dict, int, int, int, bool, bool, bool>())
        .def("evaluate", &Model::evaluate, py::arg("spatial").noconvert(),
             py::arg("nonspatial").noconvert(), py::arg("mask").noconvert(),
             py::arg("legal_outputs_only") = false);
    py::class_<Batch>(m, "Batch", py::module_local())
        .def(py::init<int, py::dict, int>())
        .def("set", &Batch::set, py::arg("slot"), py::arg("state").noconvert(),
             py::arg("rng"), py::arg("boundary") = py::none(),
             py::arg("settlement_samples_per_visit") = py::none())
        .def("remove", &Batch::remove)
        .def("advance", &Batch::advance)
        .def("submit", &Batch::submit, py::arg("values").noconvert(),
             py::arg("policies").noconvert())
        .def("done", &Batch::done)
        .def("pending_states", &Batch::pending_states)
        .def("pending_slots", &Batch::pending_slots)
        .def("result", &Batch::result);
    m.def("apply",
          [](py::array_t<int16_t, py::array::c_style> state, int action, py::object rng) {
              Random r(rng);
              return packed(checked_state(state).apply(action, r));
          });
    m.def("fresh", [](py::object rng) {
        Random r(rng);
        return packed(State::fresh(r));
    });
    m.def("next_round", [](py::array_t<int16_t, py::array::c_style> state, py::object rng) {
        Random r(rng);
        return packed(checked_state(state).next_round(r));
    });
    m.def("integers", [](py::object rng, int n, int count) {
        if (n < 1 || count < 0) {
            throw std::invalid_argument(
                "positive upper bound and nonnegative count required");
        }
        Random r(rng);
        std::vector<int> out;
        for (int i = 0; i < count; ++i) {
            out.push_back(r.integer(n));
        }
        return out;
    });
    m.def("inspect", [](py::array_t<int16_t, py::array::c_style> state) {
        auto s = checked_state(state);
        return py::make_tuple(s.legal(), s.round_scores(), s.totals(), s.game_over());
    });
    m.def("groups", [](py::array_t<int16_t, py::array::c_style> state, bool merge) {
        Groups g(checked_state(state), merge);
        return std::vector<int>(g.group.begin(), g.group.end());
    });
}
