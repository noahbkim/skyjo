#pragma once

#include <cstdint>
#include <numpy/random/bitgen.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace skyjo_native {
namespace py = pybind11;

// Use NumPy's public ABI rather than maintaining a second definition. The
// Generator owns this storage and must outlive every tree using its stream.
struct Random {
    py::object owner;
    bitgen_t *bitgen;
    explicit Random(py::object rng) : owner(std::move(rng)) {
        auto capsule = owner.attr("bit_generator").attr("capsule");
        bitgen =
            static_cast<bitgen_t *>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
        if (!bitgen) {
            throw py::error_already_set();
        }
    }
    double uniform() { return bitgen->next_double(bitgen->state); }
    int integer(int upper) {
        if (upper < 1) {
            throw std::invalid_argument("integer upper bound must be positive");
        }
        uint32_t n = uint32_t(upper);
        if (n == 1) {
            return 0;
        }
        uint64_t m = uint64_t(bitgen->next_uint32(bitgen->state)) * n;
        uint32_t low = uint32_t(m);
        if (low < n) {
            uint32_t threshold = uint32_t(-n) % n;
            while (low < threshold) {
                m = uint64_t(bitgen->next_uint32(bitgen->state)) * n;
                low = uint32_t(m);
            }
        }
        return int(m >> 32);
    }
};

} // namespace skyjo_native
