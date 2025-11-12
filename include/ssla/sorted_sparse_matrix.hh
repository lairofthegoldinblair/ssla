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

#ifndef __SORTEDSPARSEMATRIX_HH__
#define __SORTEDSPARSEMATRIX_HH__

#include <algorithm>
#include <utility>
#include <vector>

#include "ssla/sorted_sparse_matrix_fwd.hh"

namespace ssla {

template<typename InputIt1, typename InputIt2, typename OutputIt, typename Compare, typename BinaryOp>
OutputIt sparse_vector_binary_op(InputIt1 first1, InputIt1 last1,
                                 InputIt2 first2, InputIt2 last2,
                                 OutputIt d_first,
                                 Compare comp,
                                 BinaryOp op)
{
  for (; first1 != last1; ++d_first) {
    if (first2 == last2) {
      for(; first1 != last1; ++first1) {  
        *d_first++ = std::make_pair(first1->first, op(first1->second, 0));
      }
      return d_first;
    }
 
    if (comp(*first2, *first1)) {
      *d_first = std::make_pair(first2->first, op(0, first2->second));
      ++first2;
    } else if (comp(*first1, *first2)) {
      *d_first = std::make_pair(first1->first, op(first1->second, 0));
      ++first1;
    } else {
      auto val = op(first1->second, first2->second);
      if (0 != val) {
        *d_first = std::make_pair(first1->first, val);
      }
      ++first1;
      ++first2;
    }
  }
  for(; first2 != last2; ++first2) {  
    *d_first = std::make_pair(first2->first, op(0, first2->second));
  }
  return d_first;
}

template<typename MatrixIt, typename VectorIt, typename OutputIt, typename RowOp, typename ColOp>
OutputIt sparse_matrix_vector_multiply(MatrixIt matrix_first, MatrixIt matrix_last,
                                       VectorIt vector_first, VectorIt vector_last,
                                       OutputIt d_first,
                                       RowOp && row,
                                       ColOp && col)
{
  if (vector_first == vector_last ||
      matrix_first == matrix_last) {
    return d_first;
  }
  double accum = 0;
  auto current_row = row(matrix_first->first);
  auto vector_it = vector_first;
  for (; matrix_first != matrix_last; ) {
    if (current_row != row(matrix_first->first) ||
        vector_it == vector_last) {
      if (accum != 0) {
        *d_first++ = std::make_pair(current_row, accum);
      }
      accum = 0;
      while(current_row == row(matrix_first->first)) {
        ++matrix_first;
        if (matrix_first == matrix_last) {
          return d_first;
        }
      }
      current_row = row(matrix_first->first);
      vector_it = vector_first;
    }
    if (vector_it->first < col(matrix_first->first)) {
      ++vector_it;
    } else if (col(matrix_first->first) < vector_it->first) {
      ++matrix_first;
    } else {
      accum += matrix_first->second*vector_it->second;
      ++matrix_first;
      ++vector_it;
    }
  }
  if (accum != 0) {
    *d_first++ = std::make_pair(current_row, accum);
  }
  return d_first;
}

template<typename IndexType>
struct vector_index_type_traits
{
  typedef IndexType index_type;
  static bool comp(const index_type & lhs, const index_type & rhs)
  {
    return lhs < rhs;
  }
};

template<typename IndexType, typename IndexTypeTraits>
class sparse_vector : public std::vector<std::pair<IndexType, double>>
{
public:
  typedef IndexType index_type;
  typedef IndexTypeTraits index_traits_type;
  typedef std::pair<IndexType, double> element_type;
  typedef std::vector<element_type> base_type;
protected:
  sparse_vector(const base_type & v)
    :
    base_type(v)
  {
  }
  sparse_vector(base_type && v)
    :
    base_type(std::move(v))
  {
  }
public:
  sparse_vector() = default;
  sparse_vector(sparse_vector && ) = default;
  sparse_vector(const sparse_vector & ) = default;
  sparse_vector & operator=(sparse_vector && ) = default;
  sparse_vector & operator=(const sparse_vector & ) = default;
};

template<typename IndexType>
struct matrix_index_type_traits
{
  typedef IndexType index_type;
  typedef void row_type;
  typedef void column_type;

  static void row(const IndexType & )
  {
  }
  static void column(const IndexType & )
  {
  }
  static bool comp(const IndexType & , const IndexType & )
  {
    return true;
  }
};

template<typename T1, typename T2>
struct matrix_index_type_traits<std::pair<T1,T2>>
{
  typedef std::pair<T1,T2> index_type;
  typedef T1 row_type;
  typedef T2 column_type;

  static const row_type & row(const index_type & idx)
  {
    return std::get<0>(idx);
  }
  static const column_type & column(const index_type & idx)
  {
    return std::get<1>(idx);
  }
  static bool comp(const index_type & lhs, const index_type & rhs)
  {
    return row(lhs) < row(rhs) || (row(lhs) == row(rhs) && column(lhs) < column(rhs));
  }
};

template<typename IndexTypeTraits>
struct transpose_matrix_index_traits
{
  typedef typename IndexTypeTraits::index_type index_type;
  typedef typename IndexTypeTraits::column_type row_type;
  typedef typename IndexTypeTraits::row_type column_type;

  static const row_type & row(const index_type & idx)
  {
    return IndexTypeTraits::column(idx);
  }
  static const column_type & column(const index_type & idx)
  {
    return IndexTypeTraits::row(idx);
  }
  // TODO: Support return non-reference if template type needs it
  // static row_type row(const index_type & idx)
  // {
  //   return IndexTypeTraits::column(idx);
  // }
  // static column_type column(const index_type & idx)
  // {
  //   return IndexTypeTraits::row(idx);
  // }
  static bool comp(const index_type & lhs, const index_type & rhs)
  {
    return row(lhs) < row(rhs) || (row(lhs) == row(rhs) && column(lhs) < column(rhs));
  }
};

template<typename IndexType, typename IndexTypeTraits>
class sparse_matrix : public sparse_vector<IndexType>
{
  template<typename _IndexType, typename _IndexTypeTraits> friend class sparse_matrix;
public:
  typedef IndexType index_type;
  typedef IndexTypeTraits index_traits_type;
  typedef typename index_traits_type::row_type row_index_type;
  typedef typename index_traits_type::column_type column_index_type;
  typedef sparse_vector<index_type> base_type;
  typedef typename base_type::element_type element_type;
protected:
  sparse_matrix(const typename base_type::base_type & v)
    :
    base_type(v)
  {
  }
  sparse_matrix(typename base_type::base_type && v)
    :
    base_type(std::move(v))
  {
  }
public:
  sparse_matrix() = default;
  sparse_matrix(sparse_matrix && ) = default;
  sparse_matrix(const sparse_matrix & ) = default;
  sparse_matrix & operator=(sparse_matrix && ) = default;
  sparse_matrix & operator=(const sparse_matrix & ) = default;

  static const row_index_type & row_index(const index_type & idx)
  {
    return index_traits_type::row(idx);
  }
  static const column_index_type & column_index(const index_type & idx)
  {
    return index_traits_type::column(idx);
  }
  // TODO: Support return non-reference if template type needs it
  // static row_index_type row_index(const index_type & idx)
  // {
  //   return index_traits_type::row(idx);
  // }
  // static column_index_type column_index(const index_type & idx)
  // {
  //   return index_traits_type::column(idx);
  // }

  sparse_matrix<index_type, transpose_matrix_index_traits<index_traits_type>>
  transpose() const
  {
    sparse_matrix<index_type, transpose_matrix_index_traits<index_traits_type>> result(*static_cast<const typename base_type::base_type *>(this));
    std::sort(result.begin(), result.end(), [](const element_type & lhs,
                                               const element_type & rhs) {
      return transpose_matrix_index_traits<index_traits_type>::comp(lhs.first, rhs.first);
    });
    return result;
  }
};

template<typename SparseStorageType>
class sparse_storage_builder
{
public:
  typedef SparseStorageType storage_type;
  typedef typename storage_type::index_type index_type;
  typedef typename storage_type::index_traits_type index_traits_type;
  typedef typename storage_type::element_type  element_type;
private:
  storage_type obs_;
public:

  sparse_storage_builder & add(const index_type & idx, double val)
  {
    obs_.push_back(std::make_pair(idx, val));
    return *this;
  }

  void clear()
  {
    obs_.resize(0);
  }

  template<typename OutputIt>
  void build(OutputIt out)
  {
    std::sort(obs_.begin(), obs_.end(), [] (const element_type & lhs, const element_type & rhs) { return index_traits_type::comp(lhs.first, rhs.first); });

    double accum = 0;
    const index_type * idx = &obs_[0].first;
    for(const auto & elt : obs_) {
      if (*idx != elt.first) {
        if (accum != 0) {
          *out++ = std::make_pair(*idx, accum);
        }
        accum = 0;
        idx = &elt.first;
      }
      accum +=  elt.second;
    }
    if (accum != 0) {
      *out++ = std::make_pair(*idx, accum);
    }
  }

  storage_type build()
  {
    storage_type ret;
    ret.reserve(obs_.size());
    build(std::back_inserter(ret));    
    return ret;
  }
};

template<typename IndexType>
class sparse_vector_builder : public sparse_storage_builder<sparse_vector<IndexType>>
{
public:
  typedef IndexType index_type;
  typedef sparse_vector<index_type> vector_type;
  typedef vector_type storage_type;
  typedef typename vector_type::element_type  element_type;
};


template<typename IndexType, typename IndexTypeTraits = matrix_index_type_traits<IndexType>>
class sparse_matrix_builder : public sparse_storage_builder<sparse_matrix<IndexType, IndexTypeTraits>>
{
public:
  typedef IndexType index_type;
  typedef IndexTypeTraits index_traits_type;
  typedef sparse_matrix<index_type, index_traits_type> matrix_type;
  typedef matrix_type storage_type;
  typedef typename matrix_type::element_type  element_type;
};

template<typename VectorType>
VectorType sparse_vector_add(const VectorType & lhs, const VectorType & rhs)
{
  typedef typename VectorType::element_type element_type;
  typedef typename VectorType::index_traits_type index_traits_type;
  VectorType result;
  sparse_vector_binary_op(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), std::back_inserter(result),
                          [](const element_type & lhs, const element_type & rhs){ return index_traits_type::comp(lhs.first, rhs.first); },
                          [](double lhs, double rhs){ return lhs+rhs; });
  return result;
}  

template<typename VectorType>
VectorType sparse_vector_subtract(const VectorType & lhs, const VectorType & rhs)
{
  typedef typename VectorType::element_type element_type;
  typedef typename VectorType::index_traits_type index_traits_type;
  VectorType result;
  sparse_vector_binary_op(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), std::back_inserter(result),
                          [](const element_type & lhs, const element_type & rhs){ return index_traits_type::comp(lhs.first, rhs.first); },
                          [](double lhs, double rhs){ return lhs-rhs; });
  return result;
}  

template<typename MatrixType>
sparse_vector<typename MatrixType::row_index_type>
sparse_matrix_vector_multiply(const MatrixType & X,
                              const sparse_vector<typename MatrixType::column_index_type> & v)
{
  sparse_vector<typename MatrixType::row_index_type> result;
  sparse_matrix_vector_multiply(X.begin(), X.end(), v.begin(), v.end(), std::back_inserter(result),
                                [](const typename MatrixType::index_type & idx){ return MatrixType::row_index(idx); },  
                                [](const typename MatrixType::index_type & idx){ return MatrixType::column_index(idx); });
  return result;
}

template<typename IndexType, typename IndexTraitsType>
sparse_matrix<IndexType, transpose_matrix_index_traits<IndexTraitsType>> sparse_matrix_transpose(const sparse_matrix<IndexType, IndexTraitsType> & X)
{
  return X.transpose();
}
}

#endif
