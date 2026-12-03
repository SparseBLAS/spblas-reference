#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>

#include "util.hpp"
#include <spblas/spblas.hpp>

TEST(Scale, CsrCscMatrixOpt) {
  using T = float;
  using I = spblas::index_t;

  for (auto&& [m, n, nnz] : util::dims) {
    auto [values, rowptr, colind, shape, _] =
        spblas::generate_csr<T, I>(m, n, nnz);
    const auto original = values;

    spblas::operation_state state;
    spblas::csr_wrapper<T, I> a(values, rowptr, colind, shape, nnz);
    spblas::scale(state, T(2), a);
    for (std::size_t i = 0; i < values.size(); i++) {
      EXPECT_EQ(values[i], T(2) * original[i]);
    }

    spblas::csc_wrapper<T, I> a_csc(values, rowptr, colind, {I(n), I(m)}, nnz);
    spblas::scale(util::test_policy{}, state, T(0.5), a_csc);
    for (std::size_t i = 0; i < values.size(); i++) {
      EXPECT_EQ(values[i], original[i]);
    }

    spblas::matrix_opt a_opt(a);
    spblas::scale(state, -3, a_opt);
    for (std::size_t i = 0; i < values.size(); i++) {
      EXPECT_EQ(values[i], T(-3) * original[i]);
    }
  }
}

TEST(Scale, Complex) {
  using T = std::complex<double>;
  using I = spblas::index_t;

  auto [m, n, nnz] = util::dims[2];
  auto [values, rowptr, colind, shape, _] =
      spblas::generate_csr<T, I>(m, n, nnz);
  const auto original = values;

  spblas::csr_wrapper<T, I> a(values, rowptr, colind, shape, nnz);
  spblas::operation_state state;
  spblas::scale(state, T(0, 1), a);
  for (std::size_t i = 0; i < values.size(); i++) {
    EXPECT_EQ(values[i], T(0, 1) * original[i]);
  }
}

// scale() multiplies every stored value, also by zero: a NaN stays NaN
// (unlike alpha == 0 in the products, which does not read the operand).
TEST(Scale, ZeroKeepsNaN) {
  using T = double;
  using I = spblas::index_t;

  std::vector<T> values{T(1), std::numeric_limits<T>::quiet_NaN(), T(3)};
  std::vector<I> rowptr{0, 2, 3};
  std::vector<I> colind{0, 1, 1};
  spblas::csr_wrapper<T, I> a(values, rowptr, colind, {2, 2}, 3);

  spblas::operation_state state;
  spblas::scale(state, T(0), a);
  EXPECT_EQ(values[0], T(0));
  EXPECT_TRUE(std::isnan(values[1]));
  EXPECT_EQ(values[2], T(0));
}
