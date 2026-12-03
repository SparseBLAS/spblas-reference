#pragma once

#include <spblas/backend/backend.hpp>
#include <spblas/concepts.hpp>

//
// alpha == 0 for the oneMKL IE backend.
//
// The API follows the dense BLAS (SparseBLAS paper, "Consistent exception
// handling from input to output"): alpha == 0 means A and x are not read, so
// their Infs and NaNs do not propagate. MKL multiplies by alpha instead
// (0 * NaN = NaN), so the wrappers handle alpha == 0 themselves, before
// creating a handle or calling MKL.
//

namespace spblas {

namespace __mkl_iespblas {

// y = beta * z, or y = 0 if beta == 0 (z is not read then).
template <typename T, vector Z, vector Y>
void assign_scaled(T beta, Z&& z, Y&& y) {
  for (tensor_index_t<Y> i = 0; i < __backend::shape(y); i++) {
    __backend::lookup(y, i) =
        beta == T(0) ? T(0) : beta * __backend::lookup(z, i);
  }
}

// Y = beta * Z, or Y = 0 if beta == 0 (Z is not read then).
template <typename T, matrix Z, matrix Y>
void assign_scaled(T beta, Z&& z, Y&& y) {
  for (tensor_index_t<Y> i = 0; i < __backend::shape(y)[0]; i++) {
    for (tensor_index_t<Y> j = 0; j < __backend::shape(y)[1]; j++) {
      __backend::lookup(y, i, j) =
          beta == T(0) ? T(0) : beta * __backend::lookup(z, i, j);
    }
  }
}

// x = 0.
template <vector X>
void assign_zero(X&& x) {
  for (tensor_index_t<X> i = 0; i < __backend::shape(x); i++) {
    __backend::lookup(x, i) = 0;
  }
}

} // namespace __mkl_iespblas

} // namespace spblas
