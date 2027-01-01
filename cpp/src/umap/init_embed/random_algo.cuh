/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuml/common/checked_arithmetic.hpp>
#include <cuml/manifold/umapparams.h>

#include <raft/random/rng.cuh>

#include <stdint.h>

#include <cstddef>

namespace UMAPAlgo {
namespace InitEmbed {
namespace RandomInit {

using namespace ML;

template <typename T, typename nnz_t>
void launcher(nnz_t n, int d, UMAPParams* params, T* embedding, cudaStream_t stream)
{
  const std::size_t n_elements = ML::checked_mul<std::size_t>(n, params->n_components);
  uint64_t seed                = params->random_state;

  raft::random::Rng r(seed);
  r.uniform<T>(embedding, n_elements, -10, 10, stream);
}
}  // namespace RandomInit
}  // namespace InitEmbed
};  // namespace UMAPAlgo
