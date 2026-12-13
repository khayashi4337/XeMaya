// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Q4_K and Q6_K x Q8_1 matrix-vector products laid out for GPUs whose native sub-group is 16 lanes (Intel Xe2):
// a lane a whole weight block read as 16-byte vectors, the activations staged in local memory
// (src/kernels/xe/b60_mmvq.cpp says why).  The arguments are native_q4_k_mmvq's.
namespace strata::kernels {
// true: enqueued.  false, nothing enqueued, where it does not apply: STRATA_B60_MMVQ=0, n_in not a multiple of 256,
// ncols outside 1..4, weights not 16-byte aligned, a device without 16-lane sub-groups or with too little local
// memory for the activations.  The caller then takes native_q4_k_mmvq.
bool b60_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
// The same for Q6_K in the engine's split row order (kNativeQ6KRows, native_mmvq.hpp); also false where a row's
// block count is not a multiple of 8 (its pieces would not start on 16-byte boundaries).
bool b60_q6_k_rows_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b60_mmvq_enabled();   // STRATA_B60_MMVQ (default on); =0 keeps the native kernels
// for tests and benchmarks: compare against the native kernels in one process (overrides STRATA_B60_MMVQ)
void b60_mmvq_set_enabled(bool enabled);
}
