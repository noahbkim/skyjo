#pragma once

#include <algorithm>
#include <initializer_list>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <string>

namespace skyjo_native {
namespace py = pybind11;

inline void require_shape(const py::array &array, std::initializer_list<ssize_t> shape,
                          const char *name) {
    if (array.ndim() != ssize_t(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), array.shape())) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
}
} // namespace skyjo_native
