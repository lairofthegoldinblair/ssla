/**
 * Copyright (c) 2025, Akamai Technologies
 * All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 
 *   Redistributions of source code must retain the above copyright
 *   notice, this list of conditions and the following disclaimer.
 * 
 *   Redistributions in binary form must reproduce the above
 *   copyright notice, this list of conditions and the following
 *   disclaimer in the documentation and/or other materials provided
 *   with the distribution.
 * 
 *   Neither the name of the Akamai Technologies nor the names of its
 *   contributors may be used to endorse or promote products derived
 *   from this software without specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
 * INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
 * STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
 * OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <random>
#include <set>
#include "ssla/sorted_sparse_matrix.hh"
#include "Eigen/Dense"
#include "Eigen/Sparse"

#define BOOST_TEST_MODULE SortedSparseMatrixTests
#include <boost/test/data/test_case.hpp>
#include <boost/test/data/monomorphic.hpp>
#include <boost/test/unit_test.hpp>


BOOST_AUTO_TEST_CASE(SparseVectorBuilderDefaultTraitsTest)
{
  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(9, 1.0).add(1, 2.0).add(2, 3.0).add(0, 3.0);
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(4U, v.size());
  BOOST_CHECK_EQUAL(0U, std::get<0>(v[0]));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(v[0]));
  BOOST_CHECK_EQUAL(1U, std::get<0>(v[1]));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(v[1]));
  BOOST_CHECK_EQUAL(2U, std::get<0>(v[2]));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(v[2]));
  BOOST_CHECK_EQUAL(9U, std::get<0>(v[3]));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(v[3]));
}

BOOST_AUTO_TEST_CASE(SparseMatrixBuilderDefaultTraitsTest)
{
  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> m_builder;
  typedef ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>>::index_traits_type index_traits_type;
  m_builder.add({ 9U, 1000U } , 1.0).add({ 1U, 10U }, 2.0).add( { 1U, 8U }, 3.0).add( { 0U, 1000000U } , 3.0);
  auto m = m_builder.build();
  BOOST_REQUIRE_EQUAL(4U, m.size());
  BOOST_CHECK_EQUAL(0U, index_traits_type::row((std::get<0>(m[0]))));
  BOOST_CHECK_EQUAL(1000000U, index_traits_type::column(std::get<0>(m[0])));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(m[0]));
  BOOST_CHECK_EQUAL(1U, index_traits_type::row(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(8U, index_traits_type::column(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(m[1]));
  BOOST_CHECK_EQUAL(1U, index_traits_type::row(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(10U, index_traits_type::column(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(m[2]));
  BOOST_CHECK_EQUAL(9U, index_traits_type::row(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(1000U, index_traits_type::column(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(m[3]));
}

BOOST_AUTO_TEST_CASE(SparseVectorArithmeticTest)
{
  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(9, 1.0).add(1, 2.0).add(2, 3.0).add(0, 3.0);
  auto v = v_builder.build();
  v_builder.clear();
  v_builder.add(10, 1.0).add(0, 2.0).add(2, 3.0).add(6, 3.0);
  auto w = v_builder.build();
  auto ret = ssla::sparse_vector_add(v, w);
  BOOST_REQUIRE_EQUAL(6U, ret.size());
  BOOST_CHECK_EQUAL(0U, std::get<0>(ret[0]));
  BOOST_CHECK_EQUAL(5.0, std::get<1>(ret[0]));
  BOOST_CHECK_EQUAL(1U, std::get<0>(ret[1]));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(ret[1]));
  BOOST_CHECK_EQUAL(2U, std::get<0>(ret[2]));
  BOOST_CHECK_EQUAL(6.0, std::get<1>(ret[2]));
  BOOST_CHECK_EQUAL(6U, std::get<0>(ret[3]));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(ret[3]));
  BOOST_CHECK_EQUAL(9U, std::get<0>(ret[4]));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(ret[4]));
  BOOST_CHECK_EQUAL(10U, std::get<0>(ret[5]));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(ret[5]));
  ret = ssla::sparse_vector_subtract(v, w);
  BOOST_REQUIRE_EQUAL(5U, ret.size());
  BOOST_CHECK_EQUAL(0U, std::get<0>(ret[0]));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(ret[0]));
  BOOST_CHECK_EQUAL(1U, std::get<0>(ret[1]));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(ret[1]));
  BOOST_CHECK_EQUAL(6U, std::get<0>(ret[2]));
  BOOST_CHECK_EQUAL(-3.0, std::get<1>(ret[2]));
  BOOST_CHECK_EQUAL(9U, std::get<0>(ret[3]));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(ret[3]));
  BOOST_CHECK_EQUAL(10U, std::get<0>(ret[4]));
  BOOST_CHECK_EQUAL(-1.0, std::get<1>(ret[4]));
}

BOOST_AUTO_TEST_CASE(SparseMatrixBuilderDefaultTraitsWithReduceTest)
{
  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> m_builder;  
  typedef ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>>::index_traits_type index_traits_type;
  m_builder.add({ 9U, 1000U } , 1.0).add({ 1U, 10U }, 2.0).add( { 1U, 8U }, 3.0).add( { 0U, 1000000U } , 3.0).add( { 1U, 8U }, 3.0).add({ 9U, 1000U } , 1.0);
  auto m = m_builder.build();
  BOOST_REQUIRE_EQUAL(4U, m.size());
  BOOST_CHECK_EQUAL(0U, index_traits_type::row((std::get<0>(m[0]))));
  BOOST_CHECK_EQUAL(1000000U, index_traits_type::column(std::get<0>(m[0])));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(m[0]));
  BOOST_CHECK_EQUAL(1U, index_traits_type::row(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(8U, index_traits_type::column(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(6.0, std::get<1>(m[1]));
  BOOST_CHECK_EQUAL(1U, index_traits_type::row(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(10U, index_traits_type::column(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(m[2]));
  BOOST_CHECK_EQUAL(9U, index_traits_type::row(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(1000U, index_traits_type::column(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(m[3]));
}

BOOST_AUTO_TEST_CASE(SparseMatrixTransposeTest)
{
  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> m_builder;
  m_builder.add({ 9U, 1000U } , 1.0).add({ 1U, 10U }, 2.0).add( { 1U, 8U }, 3.0).add( { 0U, 1000000U } , 3.0);
  auto m = m_builder.build().transpose();
  typedef decltype(m)::index_traits_type index_traits_type;
  BOOST_REQUIRE_EQUAL(4U, m.size());
  BOOST_CHECK_EQUAL(8U, index_traits_type::row((std::get<0>(m[0]))));
  BOOST_CHECK_EQUAL(1U, index_traits_type::column(std::get<0>(m[0])));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(m[0]));
  BOOST_CHECK_EQUAL(10U, index_traits_type::row(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(1U, index_traits_type::column(std::get<0>(m[1])));
  BOOST_CHECK_EQUAL(2.0, std::get<1>(m[1]));
  BOOST_CHECK_EQUAL(1000U, index_traits_type::row(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(9U, index_traits_type::column(std::get<0>(m[2])));
  BOOST_CHECK_EQUAL(1.0, std::get<1>(m[2]));
  BOOST_CHECK_EQUAL(1000000U, index_traits_type::row(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(0U, index_traits_type::column(std::get<0>(m[3])));
  BOOST_CHECK_EQUAL(3.0, std::get<1>(m[3]));
}

BOOST_AUTO_TEST_CASE(SparseMatrixVectorMultiplyTest)
{
  Eigen::MatrixXd A(3,4);
  A << 1,2,3,3,
    0,0,6,6,
    7,0,0,0;
  Eigen::VectorXd w(4);  
  w << 1,2,3,0;

  Eigen::VectorXd expected = A*w;

  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;
  X_builder.add({0, 0}, 1.0).add({0, 1}, 2.0).add({0, 2}, 3.0).add({0, 3}, 3.0).add({1, 2}, 6.0).add({1, 3}, 6.0).add({2, 0}, 7.0);
  auto X = X_builder.build();
  BOOST_REQUIRE_EQUAL(7U, X.size());

  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(0, 1.0).add(1, 2.0).add(2, 3.0);
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(3U, v.size());
                   
  auto actual = ssla::sparse_matrix_vector_multiply(X, v);
  BOOST_REQUIRE_EQUAL(3U, actual.size());
  BOOST_CHECK_EQUAL(0U, actual[0].first);
  BOOST_CHECK_EQUAL(expected[0], actual[0].second);
  BOOST_CHECK_EQUAL(1U, actual[1].first);
  BOOST_CHECK_EQUAL(expected[1], actual[1].second);
  BOOST_CHECK_EQUAL(2U, actual[2].first);
  BOOST_CHECK_EQUAL(expected[2], actual[2].second);
}

BOOST_AUTO_TEST_CASE(SparseMatrixZeroVectorMultiplyTest)
{
  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;
  X_builder.add({0, 0}, 1.0).add({0, 1}, 2.0).add({0, 2}, 3.0).add({0, 3}, 3.0).add({1, 2}, 6.0).add({1, 3}, 6.0).add({2, 0}, 7.0);
  auto X = X_builder.build();
  BOOST_REQUIRE_EQUAL(7U, X.size());

  ssla::sparse_vector_builder<uint64_t> v_builder;  
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(0U, v.size());
                   
  auto actual = ssla::sparse_matrix_vector_multiply(X, v);
  BOOST_REQUIRE_EQUAL(0U, actual.size());
}

BOOST_AUTO_TEST_CASE(SparseZeroMatrixVectorMultiplyTest)
{
  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;
  auto X = X_builder.build();
  BOOST_REQUIRE_EQUAL(0U, X.size());

  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(0, 1.0).add(1, 2.0).add(2, 3.0);
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(3U, v.size());
                   
  auto actual = ssla::sparse_matrix_vector_multiply(X, v);
  BOOST_REQUIRE_EQUAL(0U, actual.size());
}

BOOST_AUTO_TEST_CASE(SparseMatrixVectorMultiplyAdvanceToEndTest)
{
  Eigen::MatrixXd A(3,4);
  A << 1,2,3,3,
    0,0,6,6,
    7,8,9,10;
  Eigen::VectorXd w(4);  
  w << 1,2,0,0;

  Eigen::VectorXd expected = A*w;

  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;
  X_builder.add({0, 0}, 1.0).add({0, 1}, 2.0).add({0, 2}, 3.0).add({0, 3}, 3.0).add({1, 2}, 6.0).add({1, 3}, 6.0).add({2, 0}, 7.0).add({2, 1}, 8.0).add({2, 2}, 9.0).add({2, 3}, 10.0);
  auto X = X_builder.build();
  BOOST_REQUIRE_EQUAL(10U, X.size());

  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(0, 1.0).add(1, 2.0);
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(2U, v.size());
                   
  auto actual = ssla::sparse_matrix_vector_multiply(X, v);
  BOOST_REQUIRE_EQUAL(2U, actual.size());
  BOOST_CHECK_EQUAL(0U, actual[0].first);
  BOOST_CHECK_EQUAL(expected[0], actual[0].second);
  BOOST_CHECK_EQUAL(0, expected[1]);
  BOOST_CHECK_EQUAL(2U, actual[1].first);
  BOOST_CHECK_EQUAL(expected[2], actual[1].second);
}

BOOST_AUTO_TEST_CASE(SparseMatrixVectorMultiplyRandomTest)
{
  // Seed with a real random value, if available
  std::random_device r;
  std::size_t ncols{1000};
  std::size_t nrows{100};
  for(std::size_t iters=0; iters<10; ++iters) {
    // We use these to check answers
    Eigen::SparseMatrix<double> eigenX(nrows, ncols);
    Eigen::SparseMatrix<double> eigenV(ncols, 1);
    std::vector<Eigen::Triplet<double>> eigenInit;
    // Choose a number of non zeros
    std::default_random_engine e1(r());
    std::uniform_int_distribution<std::size_t> nnz_matrix_dist(0, ncols*nrows-1);
    std::uniform_int_distribution<std::size_t> nnz_vector_dist(0, ncols-1);
    std::uniform_int_distribution<uint32_t> row_dist(0, nrows-1);
    std::uniform_int_distribution<uint32_t> col_dist(0, ncols-1);
    std::normal_distribution<double> val_dist(0, 10000000.0);
    std::size_t nnz_matrix = nnz_matrix_dist(e1);
    std::size_t nnz_vector = nnz_vector_dist(e1);
    std::set<std::pair<uint32_t, uint32_t>> matrix_indexes;
    ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;

    for(std::size_t i=0; i<nnz_matrix; ++i) {
      uint32_t r,c;
      double val;
      do {
        r = row_dist(e1);
        c = col_dist(e1);
      } while(!matrix_indexes.insert(std::make_pair(r,c)).second);

      do {
        val = val_dist(e1);
      } while(val < 1e-10 && val > -1e-10);

      X_builder.add({r, c}, val);
      eigenInit.emplace_back(r, c, val);
    }
    auto X = X_builder.build();
    BOOST_REQUIRE_EQUAL(matrix_indexes.size(), nnz_matrix);
    BOOST_REQUIRE_EQUAL(nnz_matrix, X.size());
    eigenX.setFromTriplets(eigenInit.begin(), eigenInit.end());
    BOOST_REQUIRE_EQUAL(nnz_matrix, (std::size_t) eigenX.nonZeros());
  
    eigenInit.resize(0);
    std::set<uint32_t> vector_indexes;
    ssla::sparse_vector_builder<uint64_t> v_builder;  
    for(std::size_t i=0; i<nnz_vector; ++i) {
      uint32_t c;
      double val;
      do {
        c = col_dist(e1);
      } while(!vector_indexes.insert(c).second);

      do {
        val = val_dist(e1);
      } while(val < 1e-10 && val > -1e-10);    
      v_builder.add(c, val);
      eigenInit.emplace_back(c, 0, val);
    }  
    auto v = v_builder.build();
    BOOST_REQUIRE_EQUAL(nnz_vector, v.size());
    eigenV.setFromTriplets(eigenInit.begin(), eigenInit.end());
    BOOST_REQUIRE_EQUAL(nnz_vector, (std::size_t) eigenV.nonZeros());
                   
    auto actual = ssla::sparse_matrix_vector_multiply(X, v);
    Eigen::SparseMatrix<double> expected = eigenX * eigenV;
    BOOST_REQUIRE_EQUAL(actual.size(), (std::size_t) expected.nonZeros());

    std::size_t idx = 0;
    for(const auto & y : actual) {
      BOOST_CHECK_EQUAL(static_cast<uint32_t>(expected.innerIndexPtr()[idx]), std::get<0>(y));
      BOOST_CHECK_CLOSE_FRACTION(expected.valuePtr()[idx], std::get<1>(y), 1.0e-15);
      ++idx;
    }
  }
}

BOOST_AUTO_TEST_CASE(SparseMatrixVectorMultiplyTransposeTest)
{
  Eigen::MatrixXd A(3,4);
  A << 1,2,3,3,
    0,0,6,6,
    7,0,0,0;
  Eigen::VectorXd w(3);
  w << 1,2,3;

  Eigen::VectorXd expected = A.transpose()*w;

  ssla::sparse_matrix_builder<std::pair<uint64_t, uint64_t>> X_builder;
  X_builder.add({0, 0}, 1.0).add({0, 1}, 2.0).add({0, 2}, 3.0).add({0, 3}, 3.0).add({1, 2}, 6.0).add({1, 3}, 6.0).add({2, 0}, 7.0);
  auto X = X_builder.build();
  BOOST_REQUIRE_EQUAL(7U, X.size());

  ssla::sparse_vector_builder<uint64_t> v_builder;  
  v_builder.add(0, 1.0).add(1, 2.0).add(2, 3.0);
  auto v = v_builder.build();
  BOOST_REQUIRE_EQUAL(3U, v.size());
                   
  auto actual = ssla::sparse_matrix_vector_multiply(X.transpose(), v);
  BOOST_REQUIRE_EQUAL(4U, actual.size());
  BOOST_CHECK_EQUAL(0U, actual[0].first);
  BOOST_CHECK_EQUAL(expected[0], actual[0].second);
  BOOST_CHECK_EQUAL(1U, actual[1].first);
  BOOST_CHECK_EQUAL(expected[1], actual[1].second);
  BOOST_CHECK_EQUAL(2U, actual[2].first);
  BOOST_CHECK_EQUAL(expected[2], actual[2].second);
  BOOST_CHECK_EQUAL(3U, actual[3].first);
  BOOST_CHECK_EQUAL(expected[3], actual[3].second);
}

