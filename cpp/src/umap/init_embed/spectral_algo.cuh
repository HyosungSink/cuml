/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuml/common/checked_arithmetic.hpp>
#include <cuml/manifold/spectral_embedding.hpp>
#include <cuml/manifold/umapparams.h>

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/random/rng.cuh>
#include <raft/sparse/coo.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/transform_reduce.h>

#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace UMAPAlgo {

namespace InitEmbed {

namespace SpectralInit {

using namespace ML;

namespace detail {

template <typename T>
struct AbsMaxAndNonFinite {
  T max_abs;
  bool has_nonfinite;
};

template <typename T>
void finalize_embedding(const raft::handle_t& handle,
                        T* tmp_storage,
                        T* embedding,
                        std::size_t n_elements,
                        uint64_t seed,
                        cudaStream_t stream)
{
  using summary_t             = AbsMaxAndNonFinite<T>;
  thrust::device_ptr<T> d_ptr = thrust::device_pointer_cast(tmp_storage);
  const summary_t summary     = thrust::transform_reduce(
    raft::resource::get_thrust_policy(handle),
    d_ptr,
    d_ptr + n_elements,
    [] __device__(T val) -> summary_t {
      const bool nonfinite = !isfinite(val);
      return summary_t{nonfinite ? T(0) : (val < T(0) ? -val : val), nonfinite};
    },
    summary_t{T(0), false},
    [] __device__(const summary_t& a, const summary_t& b) -> summary_t {
      return summary_t{a.max_abs > b.max_abs ? a.max_abs : b.max_abs,
                       a.has_nonfinite || b.has_nonfinite};
    });

  RAFT_EXPECTS(!summary.has_nonfinite, "Spectral embedding produced non-finite coordinates");

  const T max = summary.max_abs;

  // Reuse tmp_storage to add random noise
  raft::random::Rng r(seed);
  r.normal(tmp_storage, n_elements, T(0.0), T(0.0001), stream);

  const T scale = max > T(0) ? (T(10.0) / max) : T(0);
  if (max > T(0) && std::isfinite(scale)) {
    raft::linalg::unaryOp<T>(
      embedding, embedding, n_elements, [=] __device__(T input) { return scale * input; }, stream);
  }

  raft::linalg::add(embedding, embedding, tmp_storage, n_elements, stream);
}

}  // namespace detail

/**
 * Performs a spectral layout initialization
 */
template <typename T, typename nnz_t>
void launcher(const raft::handle_t& handle,
              nnz_t n,
              int d,
              raft::sparse::COO<float>* coo,
              UMAPParams* params,
              T* embedding)
{
  cudaStream_t stream = handle.get_stream().get();

  ASSERT(n > static_cast<nnz_t>(params->n_components),
         "Spectral layout requires n_samples > n_components");

  const std::size_t n_elements = ML::checked_mul<std::size_t>(n, params->n_components);

  ML::SpectralEmbedding::params spectral_params;
  spectral_params.n_neighbors    = params->n_neighbors;
  spectral_params.norm_laplacian = true;
  spectral_params.drop_first     = true;
  spectral_params.seed           = params->random_state;
  spectral_params.n_components =
    spectral_params.drop_first ? params->n_components + 1 : params->n_components;

  // cuVS/RAFT spectral embedding uses 32-bit int extents for both the eigenvector
  // matrix (n x spectral_params.n_components) and the Lanczos basis (n x ncv).
  RAFT_EXPECTS(n <= static_cast<nnz_t>(std::numeric_limits<int>::max()),
               "Spectral initialization requires n_samples <= INT_MAX");
  RAFT_EXPECTS(n > static_cast<nnz_t>(spectral_params.n_components),
               "Spectral initialization requires n_samples > spectral n_components");

  const std::size_t n_sz = static_cast<std::size_t>(n);
  const std::size_t ncv =
    std::min<std::size_t>(n_sz - static_cast<std::size_t>(spectral_params.n_components),
                          static_cast<std::size_t>(std::max(
                            ML::checked_add<std::size_t>(
                              ML::checked_mul<std::size_t>(2, spectral_params.n_components), 1),
                            std::size_t{20})));
  const std::size_t min_ncv = ML::checked_add<std::size_t>(spectral_params.n_components, 1);
  RAFT_EXPECTS(min_ncv < ncv && ncv < n_sz,
               "Spectral initialization requires spectral n_components + 1 < ncv < n_samples");
  const std::size_t n_spectral_elements =
    ML::checked_mul<std::size_t>(n_sz, spectral_params.n_components);
  const std::size_t n_lanczos_elements = ML::checked_mul<std::size_t>(n_sz, ncv);
  RAFT_EXPECTS(n_spectral_elements <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                 n_lanczos_elements <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "Spectral initialization requires n_samples * ncv <= INT_MAX");
  RAFT_EXPECTS(coo->nnz > 0, "Spectral initialization requires a non-empty connectivity graph");

  const int n_int = static_cast<int>(n);

  rmm::device_uvector<float> tmp_storage(n_elements, stream);
  auto tmp_embedding_view = raft::make_device_matrix_view<float, int, raft::col_major>(
    tmp_storage.data(), n_int, params->n_components);

  auto connectivity_graph_view = raft::make_device_coo_matrix_view<float, int, int, int64_t>(
    coo->vals(),
    raft::make_device_coordinate_structure_view<int, int, int64_t>(
      coo->rows(), coo->cols(), n_int, n_int, static_cast<int64_t>(coo->nnz)));

  uint64_t seed = params->random_state;

  ML::SpectralEmbedding::transform(
    handle, spectral_params, connectivity_graph_view, tmp_embedding_view);

  raft::linalg::transpose(
    handle, tmp_storage.data(), embedding, n_int, params->n_components, stream);

  detail::finalize_embedding<T>(handle, tmp_storage.data(), embedding, n_elements, seed, stream);

  RAFT_CUDA_TRY(cudaPeekAtLastError());
}
}  // namespace SpectralInit
}  // namespace InitEmbed
};  // namespace UMAPAlgo
