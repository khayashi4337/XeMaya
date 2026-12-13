// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Q4_K and Q6_K x Q8_1 matrix-vector products laid out for GPUs whose native sub-group is 16 lanes (Intel Xe2):
// a lane a whole weight block read as 16-byte vectors, the activations read from the caches beside it
// (src/kernels/xe/b60_mmvq.cpp says why and how).
//
// They take the place of native_q4_k_mmvq and of native_mmvq's kNativeQ6KRows path where they apply, and give
// the same products up to float rounding (a relative error of about 1e-7: the sums run in another order).
namespace strata::kernels {

/// Purpose: output = weights x activations for Q4_K weights (ggml's 144-byte blocks, row after row), the decode's
/// matrix-vector products, with the layout for 16-lane sub-groups.
///
/// weights           n_out rows of n_in / 256 Q4_K blocks, in device memory, 16-byte aligned
/// activations_q8_1  `columns` columns of n_in values, quantized by native_quantize_q8_1 (n_in / 32 Q8_1 blocks
///                   a column, one column after another), in device memory
/// output            `columns` columns of n_out floats (column c at output + c * n_out), in device memory
/// n_in, n_out       the matrix's columns (a multiple of 256) and rows
/// columns           the activation vectors multiplied at once (1 to 4: the decode's tokens of a verify window)
/// stream            the queue to enqueue on (a queue of the Xe runtime, as native_mmvq takes it)
///
/// Returns true when the product was enqueued.  Returns false, with nothing enqueued, where this layout does not
/// apply, and the caller then takes the native kernel: STRATA_B60_MMVQ=0 (or b60_mmvq_set_enabled(false)), n_in
/// not a multiple of 256, columns outside 1..4, the weights or the activations not 16-byte aligned, a device
/// without 16-lane sub-groups, or one whose register file cannot hold a row's block and the activations.
bool b60_q4_k_mmvq(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out, int columns,
                   void* stream);

/// Purpose: the same for Q6_K weights in the engine's split row order (kNativeQ6KRows, native_mmvq.hpp: a row's
/// low 4 bits, high 2 bits, scales and d values as four arrays, one after another).
///
/// The arguments are b60_q4_k_mmvq's, with weights in that order.  Also returns false where a row's block count
/// (n_in / 256) is not a multiple of 8: its arrays would then not start on 16-byte boundaries.
bool b60_q6_k_rows_mmvq(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out,
                        int columns, void* stream);

/// Purpose: several matrices that multiply the same activations, in one launch (the decode's q, k and v
/// projections, for example): one launch reads them faster than one each (src/kernels/xe/b60_mmvq.cpp says how
/// much).  The results are those of one call each, bit for bit.
///
/// weight_type   native_mmvq's type id: 12 (GGML's Q4_K) or kNativeQ6KRows (native_mmvq.hpp); the same for all
/// count         how many matrices: 1 to 4
/// weights       count pointers, each as b60_q4_k_mmvq's (or b60_q6_k_rows_mmvq's) weights, all n_in wide
/// outputs       count pointers, each `columns` columns of that matrix's n_out floats
/// n_outs        count row counts
/// The other arguments are b60_q4_k_mmvq's.
///
/// Returns true when all of them were enqueued; false, with nothing enqueued, where any of them could not be (as
/// for the functions above, and for another type or count), and the caller then calls native_mmvq for each.
bool b60_mmvq_group(int weight_type, int count, const void* const* weights, float* const* outputs, const int* n_outs,
                    const void* activations_q8_1, int n_in, int columns, void* stream);

/// Whether the functions above may run: STRATA_B60_MMVQ (unset or anything but 0: yes; 0: no, the native
/// kernels always), unless b60_mmvq_set_enabled set it.
bool b60_mmvq_enabled();

/// For tests and benchmarks: switch the two functions on or off in this process (overrides STRATA_B60_MMVQ),
/// so the native kernels' results and speed can be compared with these in one run.
void b60_mmvq_set_enabled(bool enabled);

}  // namespace strata::kernels
