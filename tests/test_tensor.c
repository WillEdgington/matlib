#include "matlib/tensor.h"
#include <ctest/ctest.h>
#include <stdint.h>

#define SUITE_NAME test_tensor
#define EPSILON_VAL 0.0001f

CTEST(SUITE_NAME, test_tensor_create_zero_dim) {
  size_t shape[] = {4, 0, 1};
  Tensor *t = matlib_tensor_create(3, shape);

  ASSERT_PTR_NULL(t, "matlib_tensor_create() should return a NULL pointer when "
                     "a dimension is zeros");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_create_0d) {
  size_t shape[1];
  Tensor *t = matlib_tensor_create(0, shape);

  ASSERT_PTR_NULL(
      t, "matlib_tensor_create() should return a NULL pointer when ndim is 0");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_create_3d_valid) {
  size_t shape[] = {2, 3, 4};
  Tensor *t = matlib_tensor_create(3, shape);

  ASSERT_PTR_NOT_NULL(
      t, "matlib_tensor_create() should return a valid Tensor pointer (3D)");
  ASSERT_INT_EQ(t->ndim, 3, "Tensor->ndim should match input ndim (3D)");
  ASSERT_INT_EQ(t->total_size, 24,
                "Tensor->total_size should be product of shape (3D)");
  ASSERT((uintptr_t)t->data % 32 == 0,
         "Pointer to tensor data should be 32-byte alligned");
  ASSERT(t->is_contiguous,
         "tensor->is_contiguous should be true for newly created tensor (3D)");

  ASSERT_INT_EQ(t->shape[0], 2, "");
  ASSERT_INT_EQ(t->shape[1], 3, "");
  ASSERT_INT_EQ(t->shape[2], 4, "");

  ASSERT_INT_EQ(t->strides[0], 12, "");
  ASSERT_INT_EQ(t->strides[1], 4, "");
  ASSERT_INT_EQ(t->strides[2], 1, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_create_5d_valid) {
  size_t shape[] = {3, 4, 2, 5, 2};
  Tensor *t = matlib_tensor_create(5, shape);

  ASSERT_PTR_NOT_NULL(
      t, "matlib_tensor_create() should return a valid Tensor pointer (5D)");
  ASSERT_INT_EQ(t->ndim, 5, "Tensor->ndim should match input ndim (5D)");
  ASSERT_INT_EQ(t->total_size, 240,
                "Tensor->total_size should be product of shape (5D)");
  ASSERT(t->is_contiguous,
         "tensor->is_contiguous should be true for newly created tensor (5D)");

  ASSERT_INT_EQ(t->shape[0], 3, "");
  ASSERT_INT_EQ(t->shape[1], 4, "");
  ASSERT_INT_EQ(t->shape[2], 2, "");
  ASSERT_INT_EQ(t->shape[3], 5, "");
  ASSERT_INT_EQ(t->shape[4], 2, "");

  ASSERT_INT_EQ(t->strides[0], 80, "");
  ASSERT_INT_EQ(t->strides[1], 20, "");
  ASSERT_INT_EQ(t->strides[2], 10, "");
  ASSERT_INT_EQ(t->strides[3], 2, "");
  ASSERT_INT_EQ(t->strides[4], 1, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_zeros_zero_dim) {
  size_t shape[] = {9, 4, 5, 0, 2};
  Tensor *t = matlib_tensor_zeros(5, shape);

  ASSERT_PTR_NULL(t, "matlib_tensor_zeros() should return a NULL pointer when "
                     "a dimension is zeros");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_zeros_0d) {
  size_t shape[1];
  Tensor *t = matlib_tensor_zeros(0, shape);

  ASSERT_PTR_NULL(
      t, "matlib_tensor_zeros() should return a NULL pointer when ndim is 0");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_zeros_valid) {
  size_t shape[] = {2, 6, 2, 3};
  Tensor *t = matlib_tensor_zeros(4, shape);

  ASSERT_PTR_NOT_NULL(
      t, "matlib_tensor_zeros() should return a valid Tensor pointer");
  ASSERT_INT_EQ(t->ndim, 4,
                "Zero-initialised tensor ndim value should match input ndim");
  ASSERT_INT_EQ(
      t->total_size, 72,
      "Zero-initialised tensor total_size value should be product of shape");
  ASSERT(t->is_contiguous,
         "tensor->is_contiguous should be true for zero-initialised tensor");

  ASSERT_INT_EQ(t->shape[0], 2, "");
  ASSERT_INT_EQ(t->shape[1], 6, "");
  ASSERT_INT_EQ(t->shape[2], 2, "");
  ASSERT_INT_EQ(t->shape[3], 3, "");

  ASSERT_INT_EQ(t->strides[0], 36, "");
  ASSERT_INT_EQ(t->strides[1], 6, "");
  ASSERT_INT_EQ(t->strides[2], 3, "");
  ASSERT_INT_EQ(t->strides[3], 1, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_zeros_all_items_zero) {
  size_t shape[] = {2, 1};
  Tensor *t = matlib_tensor_zeros(2, shape);
  ASSERT_DOUBLE_EQ(t->data[0], 0.0f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(t->data[1], 0.0f, EPSILON_VAL, "");
  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_ones_zero_dim) {
  size_t shape[] = {0, 7, 3};
  Tensor *t = matlib_tensor_ones(3, shape);

  ASSERT_PTR_NULL(t, "matlib_tensor_ones() should return a NULL pointer when a "
                     "dimension is zeros");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_ones_0d) {
  size_t shape[1];
  Tensor *t = matlib_tensor_ones(0, shape);

  ASSERT_PTR_NULL(
      t, "matlib_tensor_ones() should return a NULL pointer when ndim is 0");
}

CTEST(SUITE_NAME, test_tensor_ones_valid) {
  size_t shape[] = {2, 6};
  Tensor *t = matlib_tensor_ones(2, shape);

  ASSERT_PTR_NOT_NULL(
      t, "matlib_tensor_ones() should return a valid Tensor pointer");
  ASSERT_INT_EQ(t->ndim, 2,
                "One-initialised tensor ndim value should match input ndim");
  ASSERT_INT_EQ(
      t->total_size, 12,
      "One-initialised tensor total_size value should be product of shape");
  ASSERT(t->is_contiguous,
         "tensor->is_contiguous should be true for one-initialised tensor");

  ASSERT_INT_EQ(t->shape[0], 2, "");
  ASSERT_INT_EQ(t->shape[1], 6, "");

  ASSERT_INT_EQ(t->strides[0], 6, "");
  ASSERT_INT_EQ(t->strides[1], 1, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_ones_all_items_one) {
  size_t shape[] = {2};
  Tensor *t = matlib_tensor_ones(1, shape);
  ASSERT_DOUBLE_EQ(t->data[0], 1.0f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(t->data[1], 1.0f, EPSILON_VAL, "");
  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_rand_zero_dim) {
  size_t shape[] = {3, 0, 0, 5};
  Tensor *t = matlib_tensor_rand(4, shape, 5.0f, 6.0f);

  ASSERT_PTR_NULL(t, "matlib_tensor_rand() should return a NULL pointer when a "
                     "dimension is zeros");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_rand_0d) {
  size_t shape[1];
  Tensor *t = matlib_tensor_rand(0, shape, 0.0f, 10.0f);

  ASSERT_PTR_NULL(
      t, "matlib_tensor_rand() should return a NULL pointer when ndim is 0");
}

CTEST(SUITE_NAME, test_tensor_rand_valid) {
  size_t shape[] = {4, 3, 7};
  Tensor *t = matlib_tensor_rand(3, shape, -1.0f, 5.0f);

  ASSERT_PTR_NOT_NULL(
      t, "matlib_tensor_rand() should return a valid Tensor pointer");
  ASSERT_INT_EQ(
      t->ndim, 3,
      "Randomly-initialised tensor ndim value should match input ndim");
  ASSERT_INT_EQ(t->total_size, 84,
                "Randomly-initialised tensor total_size value should be "
                "product of shape");
  ASSERT(
      t->is_contiguous,
      "tensor->is_contiguous should be true for randomly-initialised tensor");

  ASSERT_INT_EQ(t->shape[0], 4, "");
  ASSERT_INT_EQ(t->shape[1], 3, "");
  ASSERT_INT_EQ(t->shape[2], 7, "");

  ASSERT_INT_EQ(t->strides[0], 21, "");
  ASSERT_INT_EQ(t->strides[1], 7, "");
  ASSERT_INT_EQ(t->strides[2], 1, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_rand_all_items_rand_in_bounds) {
  size_t shape[] = {1, 3, 1};
  Tensor *t = matlib_tensor_rand(3, shape, 2.5f, 3.1f);

  ASSERT(t->data[0] >= 2.5f && t->data[0] < 3.4f, "");
  ASSERT(t->data[1] >= 2.5f && t->data[1] < 3.4f, "");
  ASSERT(t->data[2] >= 2.5f && t->data[2] < 3.4f, "");
  ASSERT(t->data[0] != t->data[1] && t->data[0] != t->data[2] &&
             t->data[1] != t->data[2],
         "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_get_3d_in_bound) {
  size_t shape[] = {2, 2, 3};
  Tensor *t = matlib_tensor_zeros(3, shape);

  size_t coords[] = {1, 0, 2};
  // t->strides = {6, 3, 1}
  t->data[(6 * 1) + (3 * 0) + 2] = 5.6f;
  ASSERT_DOUBLE_EQ(
      matlib_tensor_get(t, coords), 5.6f, EPSILON_VAL,
      "matlib_tensor_get() call should return the value at coords (3D)");
  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_get_4d_in_bound) {
  size_t shape[] = {5, 2, 4, 4};
  Tensor *t = matlib_tensor_zeros(4, shape);

  size_t coords[] = {3, 1, 2, 1};
  // t->strides = {32, 16, 4, 1}
  t->data[(32 * 3) + (16 * 1) + (4 * 2) + 1] = 5.6f;
  ASSERT_DOUBLE_EQ(
      matlib_tensor_get(t, coords), 5.6f, EPSILON_VAL,
      "matlib_tensor_get() call should return the value at coords (4D)");
  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_set_2d_in_bound) {
  size_t shape[] = {3, 2};
  Tensor *t = matlib_tensor_zeros(2, shape);

  size_t coords1[] = {2, 0};
  matlib_tensor_set(t, coords1, 3.2f);

  size_t coords2[] = {1, 1};
  matlib_tensor_set(t, coords2, -6.3f);

  // t->strides = {2, 1}
  ASSERT_DOUBLE_EQ(t->data[2 * 2], 3.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(t->data[(2 * 1) + 1], -6.3f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(t->data[2 * 1], 0.0f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(t->data[(2 * 2) + 1], 0.0f, EPSILON_VAL, "");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_copy) {
  size_t shape[] = {2, 1};
  Tensor *t = matlib_tensor_rand(2, shape, -1.0f, 1.0f);
  Tensor *t_copy = matlib_tensor_copy(t);

  ASSERT_PTR_NOT_NULL(t_copy, "Expected non-NULL copy of contiguous tensor");
  ASSERT(t != t_copy, "Expected copy to be a distinct Tensor instance");
  ASSERT(t->buffer != t_copy->buffer,
         "Expected copy to own a separate TensorBuffer");
  ASSERT(t->data != t_copy->data,
         "Expected copy to own separate element storage");
  ASSERT_INT_EQ(t->buffer->refcount, 1,
                "Expected original buffer refcount to remain 1");
  ASSERT_INT_EQ(t_copy->buffer->refcount, 1,
                "Expected copy buffer refcount to be 1");

  ASSERT(t_copy->is_contiguous, "Expected copy tensor to be contiguous");
  ASSERT_INT_EQ(t_copy->ndim, 2,
                "Expected copy tensor to have same ndim value");
  ASSERT_INT_EQ(t_copy->total_size, 2,
                "Expected copy tensor to have same total_size");

  ASSERT(t->data[0] == t_copy->data[0], "");
  ASSERT(t->data[1] == t_copy->data[1], "");

  matlib_tensor_free(t_copy);
  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_copy_permuted_becomes_contiguous) {
  size_t shape[] = {2, 3};
  size_t axes[] = {1, 0};

  Tensor *t = matlib_tensor_rand(2, shape, -1.0f, 1.0f);
  Tensor *perm = matlib_tensor_permute(t, axes);
  Tensor *t_copy = matlib_tensor_copy(perm);

  ASSERT(t_copy->is_contiguous,
         "Expected copy of permuted tensor to be contiguous");

  ASSERT(t_copy->data[0] == perm->data[0], "");
  ASSERT(t_copy->data[1] == perm->data[3], "");
  ASSERT(t_copy->data[2] == perm->data[1], "");
  ASSERT(t_copy->data[3] == perm->data[4], "");
  ASSERT(t_copy->data[4] == perm->data[2], "");
  ASSERT(t_copy->data[5] == perm->data[5], "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(t_copy);
}

CTEST(SUITE_NAME, test_tensor_contiguous) {
  size_t shape[] = {2, 4, 3};
  Tensor *t = matlib_tensor_rand(3, shape, -1.0f, 1.0f);
  Tensor *t_cont = matlib_tensor_contiguous(t);

  ASSERT_PTR_NOT_NULL(t_cont, "Expected non-NULL view from contiguous tensor");
  ASSERT(t != t_cont,
         "Expected contiguous view to be a distinct Tensor struct");
  ASSERT(t->buffer == t_cont->buffer,
         "Expected contiguous view to share TensorBuffer");
  ASSERT(t->data == t_cont->data,
         "Expected contiguous view to point to same data");
  ASSERT_INT_EQ(t_cont->buffer->refcount, 2,
                "Expected buffer refcount to increment to 2");

  ASSERT(t_cont->is_contiguous,
         "Expected returned view to be marked contiguous");
  ASSERT_INT_EQ(t_cont->ndim, 3, "Expected ndim to remain 3");
  ASSERT_INT_EQ(t_cont->total_size, 24, "Expected total_size to remain 24");

  matlib_tensor_free(t);
  matlib_tensor_free(t_cont);
}

CTEST(SUITE_NAME, test_tensor_contiguous_transforms_non_contiguous) {
  size_t shape[] = {3, 2};
  size_t axes[] = {1, 0};

  Tensor *t = matlib_tensor_rand(2, shape, -1.0f, 1.0f);
  Tensor *perm = matlib_tensor_permute(t, axes);
  Tensor *t_cont = matlib_tensor_contiguous(perm);

  ASSERT_PTR_NOT_NULL(
      t_cont, "Expected non-NULL materialised tensor from permuted view");
  ASSERT(t_cont != perm,
         "Expected contiguous tensor to be a distinct Tensor instance");
  ASSERT(t_cont->buffer != perm->buffer,
         "Expected materialised tensor to own a new TensorBuffer");
  ASSERT(t_cont->data != perm->data,
         "Expected materialised tensor to own separate data");
  ASSERT_INT_EQ(t_cont->buffer->refcount, 1,
                "Expected new buffer refcount to be 1");

  ASSERT(t_cont->is_contiguous,
         "Expected materialised tensor to be contiguous");

  ASSERT(t_cont->data[0] == perm->data[0], "");
  ASSERT(t_cont->data[1] == perm->data[2], "");
  ASSERT(t_cont->data[2] == perm->data[4], "");
  ASSERT(t_cont->data[3] == perm->data[1], "");
  ASSERT(t_cont->data[4] == perm->data[3], "");
  ASSERT(t_cont->data[5] == perm->data[5], "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(t_cont);
}

CTEST(SUITE_NAME, test_tensor_reshape_valid) {
  size_t shape[] = {2, 3, 4};
  Tensor *t = matlib_tensor_zeros(3, shape);

  t->data[23] = 42.5f;

  size_t new_shape[] = {4, 6};
  Tensor *reshaped = matlib_tensor_reshape(t, 2, new_shape);

  ASSERT_PTR_NOT_NULL(reshaped, "matlib_tensor_reshape() should return a valid "
                                "Tensor pointer for valid total_size");
  ASSERT_INT_EQ(reshaped->ndim, 2, "Reshaped ndim should match new_ndim");
  ASSERT_INT_EQ(reshaped->total_size, 24, "Total size must remain invariant");
  ASSERT(reshaped->is_contiguous,
         "tensor->is_contiguous should be true for reshaped tensor");

  ASSERT_INT_EQ(reshaped->shape[0], 4, "");
  ASSERT_INT_EQ(reshaped->shape[1], 6, "");

  ASSERT_DOUBLE_EQ(reshaped->data[23], 42.5f, EPSILON_VAL,
                   "Data values should map correctly after reshape");

  matlib_tensor_free(t);
  matlib_tensor_free(reshaped);
}

CTEST(SUITE_NAME, test_tensor_reshape_invalid_size) {
  size_t shape[] = {2, 3, 4}; // total_size = 24
  Tensor *t = matlib_tensor_zeros(3, shape);

  size_t invalid_shape[] = {5, 5}; // total_size = 25
  Tensor *reshaped = matlib_tensor_reshape(t, 2, invalid_shape);

  ASSERT_PTR_NULL(
      reshaped,
      "matlib_tensor_reshape() should return NULL when total_size mismatches");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_reshape_invalid_ndim) {
  size_t shape[] = {2, 2};
  Tensor *t = matlib_tensor_zeros(2, shape);

  Tensor *reshaped = matlib_tensor_reshape(t, 0, shape);
  ASSERT_PTR_NULL(
      reshaped,
      "matlib_tensor_reshape() should return NULL when new_ndim is 0");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_permute_valid_3d) {
  size_t shape[] = {2, 3, 4};
  Tensor *t = matlib_tensor_zeros(3, shape);

  size_t coords_orig[] = {1, 2, 3};
  matlib_tensor_set(t, coords_orig, 99.0f);

  size_t axes[] = {2, 0, 1};
  Tensor *permuted = matlib_tensor_permute(t, axes);

  ASSERT_PTR_NOT_NULL(
      permuted, "matlib_tensor_permute() should return a valid tensor pointer");
  ASSERT_INT_EQ(permuted->ndim, 3, "Permuted ndim should match original ndim");
  ASSERT(!permuted->is_contiguous,
         "Permuted tensor is_contiguous member should be false");
  ASSERT(t->buffer == permuted->buffer,
         "Permuted tensor should share buffer with origin");
  ASSERT_INT_EQ(permuted->buffer->refcount, 2,
                "Shared TensorBuffer refcount should be incremented");

  // shape permutation = {4, 2, 3}
  ASSERT_INT_EQ(permuted->shape[0], 4, "");
  ASSERT_INT_EQ(permuted->shape[1], 2, "");
  ASSERT_INT_EQ(permuted->shape[2], 3, "");

  // strides permutation = {1, 12, 4}
  ASSERT_INT_EQ(permuted->strides[0], 1, "");
  ASSERT_INT_EQ(permuted->strides[1], 12, "");
  ASSERT_INT_EQ(permuted->strides[2], 4, "");

  size_t coords_perm[] = {3, 1, 2};
  ASSERT_DOUBLE_EQ(
      matlib_tensor_get(permuted, coords_perm), 99.0f, EPSILON_VAL,
      "Permuted tensor should access correct data via remapped coordinates");

  matlib_tensor_free(t);
  matlib_tensor_free(permuted);
}

CTEST(SUITE_NAME, test_tensor_permute_reversion) {
  const size_t shape[] = {2, 6, 5, 3};
  const size_t axes[] = {1, 3, 0, 2};
  const size_t axes_revert[] = {2, 0, 3, 1};

  Tensor *t = matlib_tensor_create(4, shape);
  Tensor *perm = matlib_tensor_permute(t, axes);
  Tensor *reversion = matlib_tensor_permute(perm, axes_revert);

  ASSERT(reversion->is_contiguous, "Reverting a permuted tensor through "
                                   "permutation should make contiguous tensor");

  ASSERT_INT_EQ(reversion->shape[0], 2, "");
  ASSERT_INT_EQ(reversion->shape[1], 6, "");
  ASSERT_INT_EQ(reversion->shape[2], 5, "");
  ASSERT_INT_EQ(reversion->shape[3], 3, "");

  ASSERT_INT_EQ(reversion->strides[0], 90, "");
  ASSERT_INT_EQ(reversion->strides[1], 15, "");
  ASSERT_INT_EQ(reversion->strides[2], 3, "");
  ASSERT_INT_EQ(reversion->strides[3], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(reversion);
}

CTEST(SUITE_NAME, test_tensor_permute_unit_dims_contiguous) {
  size_t shape[] = {1, 2};
  Tensor *t = matlib_tensor_create(2, shape);

  const size_t axes[] = {1, 0};
  Tensor *permuted = matlib_tensor_permute(t, axes);

  ASSERT_PTR_NOT_NULL(
      permuted, "matlib_tensor_permute() should return a valid tensor pointer");
  ASSERT(
      permuted->is_contiguous,
      "Permuting a tensor with >= ndim - 1 size-1 dims should stay contiguous");
  ASSERT_INT_EQ(permuted->shape[0], 2, "");
  ASSERT_INT_EQ(permuted->shape[1], 1, "");
  ASSERT_INT_EQ(permuted->strides[0], 1, "");
  ASSERT_INT_EQ(permuted->strides[1], 2, "");

  matlib_tensor_free(t);
  matlib_tensor_free(permuted);
}

CTEST(SUITE_NAME, test_tensor_permute_non_unit_order_contiguous) {
  size_t shape[] = {1, 3, 1, 2};
  Tensor *t = matlib_tensor_create(4, shape);

  const size_t axes[] = {1, 3, 2, 0};
  Tensor *permuted = matlib_tensor_permute(t, axes);

  ASSERT_PTR_NOT_NULL(
      permuted, "matlib_tensor_permute() should return a valid tensor pointer");
  ASSERT(permuted->is_contiguous, "Permuting size-1 dims while keeping shape > "
                                  "1 order should stay contiguous");
  ASSERT_INT_EQ(permuted->shape[0], 3, "");
  ASSERT_INT_EQ(permuted->shape[1], 2, "");
  ASSERT_INT_EQ(permuted->shape[2], 1, "");
  ASSERT_INT_EQ(permuted->shape[3], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(permuted);
}

CTEST(SUITE_NAME, test_tensor_transpose_valid_4d) {
  size_t shape[] = {2, 4, 3, 2};
  Tensor *t = matlib_tensor_zeros(4, shape);

  size_t coords_orig[] = {1, 3, 0, 1};
  matlib_tensor_set(t, coords_orig, 83.0f);

  Tensor *transposed = matlib_tensor_transpose(t, 0, 2);

  ASSERT_PTR_NOT_NULL(
      transposed,
      "matlib_tensor_transpose() should return a valid tensor pointer");
  ASSERT_INT_EQ(transposed->ndim, 4,
                "Transposed ndim should match original ndim");
  ASSERT(!transposed->is_contiguous,
         "Transposed tensor is_contiguous member should be false");
  ASSERT(t->buffer == transposed->buffer,
         "Transposed tensor should share buffer with origin");
  ASSERT_INT_EQ(transposed->buffer->refcount, 2,
                "Shared TensorBuffer refcount should be incremented");

  // transposed shape = {3, 4, 2, 2}
  ASSERT_INT_EQ(transposed->shape[0], 3, "");
  ASSERT_INT_EQ(transposed->shape[1], 4, "");
  ASSERT_INT_EQ(transposed->shape[2], 2, "");
  ASSERT_INT_EQ(transposed->shape[3], 2, "");

  // transposed strides = {2, 6, 24, 1}
  ASSERT_INT_EQ(transposed->strides[0], 2, "");
  ASSERT_INT_EQ(transposed->strides[1], 6, "");
  ASSERT_INT_EQ(transposed->strides[2], 24, "");
  ASSERT_INT_EQ(transposed->strides[3], 1, "");

  size_t t_coords[] = {0, 3, 1, 1};
  ASSERT_DOUBLE_EQ(
      matlib_tensor_get(transposed, t_coords), 83.0f, EPSILON_VAL,
      "Transposed tensor should access correct data via remapped coordinates");

  matlib_tensor_free(t);
  matlib_tensor_free(transposed);
}

CTEST(SUITE_NAME, test_tensor_transpose_reversion) {
  const size_t shape[] = {4, 3, 6};

  Tensor *t = matlib_tensor_create(3, shape);
  Tensor *transposed = matlib_tensor_transpose(t, 1, 2);
  Tensor *reversion = matlib_tensor_transpose(transposed, 1, 2);

  ASSERT(reversion->is_contiguous,
         "Reverting a transposed tensor through "
         "transposition should make contiguous tensor");

  ASSERT_INT_EQ(reversion->shape[0], 4, "");
  ASSERT_INT_EQ(reversion->shape[1], 3, "");
  ASSERT_INT_EQ(reversion->shape[2], 6, "");

  ASSERT_INT_EQ(reversion->strides[0], 18, "");
  ASSERT_INT_EQ(reversion->strides[1], 6, "");
  ASSERT_INT_EQ(reversion->strides[2], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(transposed);
  matlib_tensor_free(reversion);
}

CTEST(SUITE_NAME, test_tensor_transpose_unit_dims_contiguous) {
  size_t shape[] = {1, 2};
  Tensor *t = matlib_tensor_create(2, shape);
  Tensor *transposed = matlib_tensor_transpose(t, 0, 1);

  ASSERT_PTR_NOT_NULL(
      transposed,
      "matlib_tensor_transpose() should return a valid tensor pointer");
  ASSERT(transposed->is_contiguous, "Transposing a tensor with >= ndim - 1 "
                                    "size-1 dims should stay contiguous");
  ASSERT_INT_EQ(transposed->shape[0], 2, "");
  ASSERT_INT_EQ(transposed->shape[1], 1, "");
  ASSERT_INT_EQ(transposed->strides[0], 1, "");
  ASSERT_INT_EQ(transposed->strides[1], 2, "");

  matlib_tensor_free(t);
  matlib_tensor_free(transposed);
}

CTEST(SUITE_NAME, test_tensor_transpose_non_unit_order_contiguous) {
  size_t shape[] = {1, 3, 1, 2};
  Tensor *t = matlib_tensor_create(4, shape);
  Tensor *transposed = matlib_tensor_transpose(t, 0, 1);

  ASSERT_PTR_NOT_NULL(
      transposed,
      "matlib_tensor_transpose() should return a valid tensor pointer");
  ASSERT(transposed->is_contiguous, "Transposing size-1 dims while keeping "
                                    "shape > 1 order should stay contiguous");
  ASSERT_INT_EQ(transposed->shape[0], 3, "");
  ASSERT_INT_EQ(transposed->shape[1], 1, "");
  ASSERT_INT_EQ(transposed->shape[2], 1, "");
  ASSERT_INT_EQ(transposed->shape[3], 2, "");

  matlib_tensor_free(t);
  matlib_tensor_free(transposed);
}

CTEST(SUITE_NAME, test_tensor_permuted_reshape) {
  const size_t shape[] = {2, 3};
  const size_t axes[] = {1, 0};

  Tensor *t = matlib_tensor_create(2, shape);
  Tensor *perm = matlib_tensor_permute(t, axes);

  const size_t new_shape[] = {1, 1, 6};
  Tensor *reshaped = matlib_tensor_reshape(perm, 3, new_shape);

  ASSERT(reshaped->is_contiguous,
         "Reshaped, permuted tensor should be contiguous");
  ASSERT_INT_EQ(reshaped->buffer->refcount, 1,
                "Reshaped, permuted tensor should contain new buffer");

  ASSERT_INT_EQ(reshaped->strides[0], 6, "");
  ASSERT_INT_EQ(reshaped->strides[1], 6, "");
  ASSERT_INT_EQ(reshaped->strides[2], 1, "");

  ASSERT(reshaped->data[0] == perm->data[0], "");
  ASSERT(reshaped->data[1] == perm->data[3], "");
  ASSERT(reshaped->data[2] == perm->data[1], "");
  ASSERT(reshaped->data[3] == perm->data[4], "");
  ASSERT(reshaped->data[4] == perm->data[2], "");
  ASSERT(reshaped->data[5] == perm->data[5], "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(reshaped);
}

CTEST(SUITE_NAME, test_tensor_squeeze_valid) {
  size_t shape[] = {2, 1, 3, 4};
  Tensor *t = matlib_tensor_create(4, shape);

  Tensor *squeezed = matlib_tensor_squeeze(t, 1);

  ASSERT_PTR_NOT_NULL(
      squeezed,
      "matlib_tensor_squeeze() should return non-NULL Tensor pointer");
  ASSERT(t->buffer == squeezed->buffer,
         "Squeezed tensor TensorBuffer should match the input tensor");
  ASSERT_INT_EQ(squeezed->buffer->refcount, 2,
                "Shared TensorBuffer refcount should be incremented");
  ASSERT_INT_EQ(
      squeezed->ndim, 3,
      "Squeezed tensors ndim (number of dimensions) should decrement by 1");

  ASSERT_INT_EQ(squeezed->shape[0], 2, "");
  ASSERT_INT_EQ(squeezed->shape[1], 3, "");
  ASSERT_INT_EQ(squeezed->shape[2], 4, "");

  ASSERT_INT_EQ(squeezed->strides[0], 12, "");
  ASSERT_INT_EQ(squeezed->strides[1], 4, "");
  ASSERT_INT_EQ(squeezed->strides[2], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_squeeze_invalid) {
  size_t shape[] = {1, 5, 2};
  Tensor *t = matlib_tensor_create(3, shape);

  Tensor *squeezed = matlib_tensor_squeeze(t, 2);

  ASSERT_PTR_NOT_NULL(squeezed, "Invalid matlib_tensor_squeeze() call should "
                                "still return non-NULL Tensor pointer");
  ASSERT_INT_EQ(squeezed->ndim, 3,
                "Unsuccessful squeezed attempt tensor should have same ndim as "
                "input tensor");

  ASSERT_INT_EQ(squeezed->shape[0], 1, "");
  ASSERT_INT_EQ(squeezed->shape[1], 5, "");
  ASSERT_INT_EQ(squeezed->shape[2], 2, "");

  ASSERT_INT_EQ(squeezed->strides[0], 10, "");
  ASSERT_INT_EQ(squeezed->strides[1], 2, "");
  ASSERT_INT_EQ(squeezed->strides[2], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_squeeze_non_contiguous) {
  size_t shape[] = {2, 3, 1};
  Tensor *t = matlib_tensor_create(3, shape);
  Tensor *non_cont = matlib_tensor_transpose(t, 0, 1);

  Tensor *squeezed = matlib_tensor_squeeze(non_cont, 2);

  ASSERT_INT_EQ(
      squeezed->ndim, 2,
      "Squeezed non-contiguous tensor ndim value should decrement by 1");
  ASSERT(!squeezed->is_contiguous, "Squeezed tensor should be non-contiguous "
                                   "for non-contiguous input tensor");

  ASSERT_INT_EQ(squeezed->shape[0], 3, "");
  ASSERT_INT_EQ(squeezed->shape[1], 2, "");

  ASSERT_INT_EQ(squeezed->strides[0], 1, "");
  ASSERT_INT_EQ(squeezed->strides[1], 3, "");

  matlib_tensor_free(t);
  matlib_tensor_free(non_cont);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_squeeze_all_valid) {
  size_t shape[] = {3, 1, 1, 5, 4, 7, 1};
  Tensor *t = matlib_tensor_create(7, shape);

  Tensor *squeezed = matlib_tensor_squeeze_all(t);

  ASSERT_PTR_NOT_NULL(
      squeezed,
      "matlib_tensor_squeeze_all() should return non-NULL Tensor pointer");
  ASSERT(t->buffer == squeezed->buffer,
         "Squeezed (squeeze all) tensor TensorBuffer should match the input "
         "tensor");
  ASSERT_INT_EQ(squeezed->buffer->refcount, 2,
                "Shared TensorBuffer refcount should be incremented");
  ASSERT_INT_EQ(squeezed->ndim, 4,
                "Squeezed tensors ndim (number of dimensions) should decrement "
                "by number of dims squeezed");

  ASSERT_INT_EQ(squeezed->shape[0], 3, "");
  ASSERT_INT_EQ(squeezed->shape[1], 5, "");
  ASSERT_INT_EQ(squeezed->shape[2], 4, "");
  ASSERT_INT_EQ(squeezed->shape[3], 7, "");

  ASSERT_INT_EQ(squeezed->strides[0], 140, "");
  ASSERT_INT_EQ(squeezed->strides[1], 28, "");
  ASSERT_INT_EQ(squeezed->strides[2], 7, "");
  ASSERT_INT_EQ(squeezed->strides[3], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_squeeze_all_no_ones) {
  size_t shape[] = {2, 9, 4};
  Tensor *t = matlib_tensor_create(3, shape);

  Tensor *squeezed = matlib_tensor_squeeze_all(t);

  ASSERT_INT_EQ(squeezed->ndim, 3,
                "Unsuccessful squeezed attempt tensor should have same ndim as "
                "input tensor");

  ASSERT_INT_EQ(squeezed->shape[0], 2, "");
  ASSERT_INT_EQ(squeezed->shape[1], 9, "");
  ASSERT_INT_EQ(squeezed->shape[2], 4, "");

  ASSERT_INT_EQ(squeezed->strides[0], 36, "");
  ASSERT_INT_EQ(squeezed->strides[1], 4, "");
  ASSERT_INT_EQ(squeezed->strides[2], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_squeeze_all_non_contiguous) {
  size_t shape[] = {2, 1, 3, 1};
  Tensor *t = matlib_tensor_create(4, shape);
  Tensor *non_cont = matlib_tensor_transpose(t, 0, 2);

  Tensor *squeezed = matlib_tensor_squeeze_all(non_cont);

  ASSERT_INT_EQ(squeezed->ndim, 2,
                "Squeezed non-contiguous tensor ndim value should decrement by "
                "number of squeezed dims");
  ASSERT(!squeezed->is_contiguous, "Squeezed tensor should be non-contiguous "
                                   "for non-contiguous input tensor");

  ASSERT_INT_EQ(squeezed->shape[0], 3, "");
  ASSERT_INT_EQ(squeezed->shape[1], 2, "");

  ASSERT_INT_EQ(squeezed->strides[0], 1, "");
  ASSERT_INT_EQ(squeezed->strides[1], 3, "");

  matlib_tensor_free(t);
  matlib_tensor_free(non_cont);
  matlib_tensor_free(squeezed);
}

CTEST(SUITE_NAME, test_tensor_unsqueeze_valid) {
  size_t shape[] = {4, 3};
  Tensor *t = matlib_tensor_create(2, shape);

  Tensor *unsqueezed = matlib_tensor_unsqueeze(t, 1);

  ASSERT_PTR_NOT_NULL(
      unsqueezed,
      "matlib_tensor_unsqueeze() should return non-NULL Tensor pointer");
  ASSERT(t->buffer == unsqueezed->buffer,
         "Unsqueezed tensor TensorBuffer should match the input "
         "tensor");
  ASSERT_INT_EQ(unsqueezed->buffer->refcount, 2,
                "Shared TensorBuffer refcount should be incremented");
  ASSERT_INT_EQ(
      unsqueezed->ndim, 3,
      "Unsqueezed tensors ndim (number of dimensions) should increment by 1");

  ASSERT_INT_EQ(unsqueezed->shape[0], 4, "");
  ASSERT_INT_EQ(unsqueezed->shape[1], 1, "");
  ASSERT_INT_EQ(unsqueezed->shape[2], 3, "");

  ASSERT_INT_EQ(unsqueezed->strides[0], 3, "");
  ASSERT_INT_EQ(unsqueezed->strides[1], 1, "");
  ASSERT_INT_EQ(unsqueezed->strides[2], 1, "");

  matlib_tensor_free(t);
  matlib_tensor_free(unsqueezed);
}

CTEST(SUITE_NAME, test_tensor_unsqueeze_non_contiguous) {
  size_t shape[] = {2, 3, 4};
  Tensor *t = matlib_tensor_create(3, shape);
  Tensor *non_cont = matlib_tensor_transpose(t, 1, 2);

  Tensor *unsqueezed = matlib_tensor_unsqueeze(non_cont, 2);

  ASSERT_INT_EQ(
      unsqueezed->ndim, 4,
      "Unsqueezed non-contiguous tensor ndim value should increment by 1");
  ASSERT(!unsqueezed->is_contiguous,
         "Unsqueezed tensor should be non-contiguous for non-contiguous input "
         "tensor");

  ASSERT_INT_EQ(unsqueezed->shape[0], 2, "");
  ASSERT_INT_EQ(unsqueezed->shape[1], 4, "");
  ASSERT_INT_EQ(unsqueezed->shape[2], 1, "");
  ASSERT_INT_EQ(unsqueezed->shape[3], 3, "");

  ASSERT_INT_EQ(unsqueezed->strides[0], 12, "");
  ASSERT_INT_EQ(unsqueezed->strides[1], 1, "");
  ASSERT_INT_EQ(unsqueezed->strides[2], 4, "");
  ASSERT_INT_EQ(unsqueezed->strides[3], 4, "");

  matlib_tensor_free(t);
  matlib_tensor_free(non_cont);
  matlib_tensor_free(unsqueezed);
}

CTEST(SUITE_NAME, test_tensor_add_2d) {
  size_t shape[] = {2, 2};
  Tensor *a = matlib_tensor_rand(2, shape, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(2, shape, -10.0f, 10.0f);

  Tensor *c = matlib_tensor_add(a, b);

  ASSERT_PTR_NOT_NULL(
      c, "matlib_tensor_add() should return a valid Tensor pointer");
  ASSERT_INT_EQ(c->ndim, 2, "Result tensor should match input ndims");
  ASSERT_INT_EQ(c->total_size, 4,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(c->shape[0], 2, "");
  ASSERT_INT_EQ(c->shape[1], 2, "");

  ASSERT_INT_EQ(c->strides[0], 2, "");
  ASSERT_INT_EQ(c->strides[1], 1, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] + b->data[0], EPSILON_VAL,
                   "Element at flat index 0 should equal sum of inputs");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] + b->data[1], EPSILON_VAL,
                   "Element at flat index 1 should equal sum of inputs");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] + b->data[2], EPSILON_VAL,
                   "Element at flat index 2 should equal sum of inputs");
  ASSERT_DOUBLE_EQ(c->data[3], a->data[3] + b->data[3], EPSILON_VAL,
                   "Element at flat index 3 should equal sum of inputs");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_add_non_contiguous) {
  size_t shape_a[] = {2, 3};
  size_t shape_b[] = {3, 2};
  size_t axes[] = {1, 0};

  Tensor *a = matlib_tensor_rand(2, shape_a, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(2, shape_b, -10.0f, 10.0f);
  Tensor *b_perm = matlib_tensor_permute(b, axes);
  Tensor *c = matlib_tensor_add(a, b_perm);

  ASSERT(c->is_contiguous, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] + b_perm->data[0], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] + b_perm->data[2], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] + b_perm->data[4], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[3], a->data[3] + b_perm->data[1], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[4], a->data[4] + b_perm->data[3], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[5], a->data[5] + b_perm->data[5], EPSILON_VAL, "");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(b_perm);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_sub_3d) {
  size_t shape[] = {1, 3, 1};
  Tensor *a = matlib_tensor_rand(3, shape, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(3, shape, -10.0f, 10.0f);

  Tensor *c = matlib_tensor_sub(a, b);

  ASSERT_PTR_NOT_NULL(
      c, "matlib_tensor_sub() should return a valid Tensor pointer");
  ASSERT_INT_EQ(c->ndim, 3, "Result tensor should match input ndims");
  ASSERT_INT_EQ(c->total_size, 3,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(c->shape[0], 1, "");
  ASSERT_INT_EQ(c->shape[1], 3, "");
  ASSERT_INT_EQ(c->shape[2], 1, "");

  ASSERT_INT_EQ(c->strides[0], 3, "");
  ASSERT_INT_EQ(c->strides[1], 1, "");
  ASSERT_INT_EQ(c->strides[2], 1, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] - b->data[0], EPSILON_VAL,
                   "Element at flat index 0 should equal difference of inputs");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] - b->data[1], EPSILON_VAL,
                   "Element at flat index 1 should equal difference of inputs");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] - b->data[2], EPSILON_VAL,
                   "Element at flat index 2 should equal difference of inputs");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_sub_non_contiguous) {
  size_t shape_a[] = {3, 2};
  size_t shape_b[] = {2, 3};
  size_t axes[] = {1, 0};

  Tensor *a = matlib_tensor_rand(2, shape_a, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(2, shape_b, -10.0f, 10.0f);
  Tensor *b_perm = matlib_tensor_permute(b, axes);
  Tensor *c = matlib_tensor_sub(a, b_perm);

  ASSERT(c->is_contiguous, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] - b_perm->data[0], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] - b_perm->data[3], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] - b_perm->data[1], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[3], a->data[3] - b_perm->data[4], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[4], a->data[4] - b_perm->data[2], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[5], a->data[5] - b_perm->data[5], EPSILON_VAL, "");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(b_perm);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_mul_elementwise_4d) {
  size_t shape[] = {1, 2, 1, 2};
  Tensor *a = matlib_tensor_rand(4, shape, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(4, shape, -10.0f, 10.0f);

  Tensor *c = matlib_tensor_mul_elementwise(a, b);

  ASSERT_PTR_NOT_NULL(
      c,
      "matlib_tensor_mul_elementwise() should return a valid Tensor pointer");
  ASSERT_INT_EQ(c->ndim, 4, "Result tensor should match input ndims");
  ASSERT_INT_EQ(c->total_size, 4,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(c->shape[0], 1, "");
  ASSERT_INT_EQ(c->shape[1], 2, "");
  ASSERT_INT_EQ(c->shape[2], 1, "");
  ASSERT_INT_EQ(c->shape[3], 2, "");

  ASSERT_INT_EQ(c->strides[0], 4, "");
  ASSERT_INT_EQ(c->strides[1], 2, "");
  ASSERT_INT_EQ(c->strides[2], 2, "");
  ASSERT_INT_EQ(c->strides[3], 1, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] * b->data[0], EPSILON_VAL,
                   "Element at flat index 0 should equal product of inputs");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] * b->data[1], EPSILON_VAL,
                   "Element at flat index 1 should equal product of inputs");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] * b->data[2], EPSILON_VAL,
                   "Element at flat index 2 should equal product of inputs");
  ASSERT_DOUBLE_EQ(c->data[3], a->data[3] * b->data[3], EPSILON_VAL,
                   "Element at flat index 3 should equal product of inputs");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_mul_elementwise_non_contiguous) {
  size_t shape_a[] = {1, 3, 2};
  size_t shape_b[] = {2, 1, 3};
  size_t axes[] = {1, 2, 0};

  Tensor *a = matlib_tensor_rand(3, shape_a, -10.0f, 10.0f);
  Tensor *b = matlib_tensor_rand(3, shape_b, -10.0f, 10.0f);
  Tensor *b_perm = matlib_tensor_permute(b, axes);
  Tensor *c = matlib_tensor_mul_elementwise(a, b_perm);

  ASSERT(c->is_contiguous, "");

  ASSERT_DOUBLE_EQ(c->data[0], a->data[0] * b_perm->data[0], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[1], a->data[1] * b_perm->data[3], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[2], a->data[2] * b_perm->data[1], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[3], a->data[3] * b_perm->data[4], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[4], a->data[4] * b_perm->data[2], EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(c->data[5], a->data[5] * b_perm->data[5], EPSILON_VAL, "");

  matlib_tensor_free(a);
  matlib_tensor_free(b);
  matlib_tensor_free(b_perm);
  matlib_tensor_free(c);
}

CTEST(SUITE_NAME, test_tensor_add_scalar_3d) {
  size_t shape[] = {1, 3, 1};
  Tensor *t = matlib_tensor_rand(3, shape, -10.0f, 10.0f);

  Tensor *res = matlib_tensor_add_scalar(t, 4.1f);

  ASSERT_PTR_NOT_NULL(
      res, "matlib_tensor_add_scalar() should return a valid Tensor pointer");
  ASSERT_INT_EQ(res->ndim, 3, "Result tensor should match input ndims");
  ASSERT_INT_EQ(res->total_size, 3,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(res->shape[0], 1, "");
  ASSERT_INT_EQ(res->shape[1], 3, "");
  ASSERT_INT_EQ(res->shape[2], 1, "");

  ASSERT_INT_EQ(res->strides[0], 3, "");
  ASSERT_INT_EQ(res->strides[1], 1, "");
  ASSERT_INT_EQ(res->strides[2], 1, "");

  ASSERT_DOUBLE_EQ(res->data[0], t->data[0] + 4.1f, EPSILON_VAL,
                   "Element at flat index 0 should equal input + scalar");
  ASSERT_DOUBLE_EQ(res->data[1], t->data[1] + 4.1f, EPSILON_VAL,
                   "Element at flat index 1 should equal input + scalar");
  ASSERT_DOUBLE_EQ(res->data[2], t->data[2] + 4.1f, EPSILON_VAL,
                   "Element at flat index 2 should equal input + scalar");

  matlib_tensor_free(t);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_add_scalar_non_contiguous) {
  size_t shape[] = {2, 3};
  size_t axes[] = {1, 0};

  Tensor *t = matlib_tensor_rand(2, shape, -10.0f, 10.0f);
  Tensor *perm = matlib_tensor_permute(t, axes);

  Tensor *res = matlib_tensor_add_scalar(perm, 3.23f);

  ASSERT(res->is_contiguous, "");

  ASSERT_DOUBLE_EQ(res->data[0], perm->data[0] + 3.23f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[1], perm->data[3] + 3.23f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[2], perm->data[1] + 3.23f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[3], perm->data[4] + 3.23f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[4], perm->data[2] + 3.23f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[5], perm->data[5] + 3.23f, EPSILON_VAL, "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_sub_scalar_4d) {
  size_t shape[] = {1, 2, 2, 1};
  Tensor *t = matlib_tensor_rand(4, shape, -10.0f, 10.0f);

  Tensor *res = matlib_tensor_sub_scalar(t, 5.8f);

  ASSERT_PTR_NOT_NULL(
      res, "matlib_tensor_sub_scalar() should return a valid Tensor pointer");
  ASSERT_INT_EQ(res->ndim, 4, "Result tensor should match input ndims");
  ASSERT_INT_EQ(res->total_size, 4,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(res->shape[0], 1, "");
  ASSERT_INT_EQ(res->shape[1], 2, "");
  ASSERT_INT_EQ(res->shape[2], 2, "");
  ASSERT_INT_EQ(res->shape[3], 1, "");

  ASSERT_INT_EQ(res->strides[0], 4, "");
  ASSERT_INT_EQ(res->strides[1], 2, "");
  ASSERT_INT_EQ(res->strides[2], 1, "");
  ASSERT_INT_EQ(res->strides[3], 1, "");

  ASSERT_DOUBLE_EQ(res->data[0], t->data[0] - 5.8f, EPSILON_VAL,
                   "Element at flat index 0 should equal input - scalar");
  ASSERT_DOUBLE_EQ(res->data[1], t->data[1] - 5.8f, EPSILON_VAL,
                   "Element at flat index 1 should equal input - scalar");
  ASSERT_DOUBLE_EQ(res->data[2], t->data[2] - 5.8f, EPSILON_VAL,
                   "Element at flat index 2 should equal input - scalar");
  ASSERT_DOUBLE_EQ(res->data[3], t->data[3] - 5.8f, EPSILON_VAL,
                   "Element at flat index 3 should equal input - scalar");

  matlib_tensor_free(t);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_sub_scalar_non_contiguous) {
  size_t shape[] = {3, 2};
  size_t axes[] = {1, 0};

  Tensor *t = matlib_tensor_rand(2, shape, -10.0f, 10.0f);
  Tensor *perm = matlib_tensor_permute(t, axes);

  Tensor *res = matlib_tensor_sub_scalar(perm, 12.4f);

  ASSERT(res->is_contiguous, "");

  ASSERT_DOUBLE_EQ(res->data[0], perm->data[0] - 12.4f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[1], perm->data[2] - 12.4f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[2], perm->data[4] - 12.4f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[3], perm->data[1] - 12.4f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[4], perm->data[3] - 12.4f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[5], perm->data[5] - 12.4f, EPSILON_VAL, "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_scale_2d) {
  size_t shape[] = {3, 1};
  Tensor *t = matlib_tensor_rand(2, shape, -10.0f, 10.0f);

  Tensor *res = matlib_tensor_scale(t, 2.8f);

  ASSERT_PTR_NOT_NULL(
      res, "matlib_tensor_scale() should return a valid Tensor pointer");
  ASSERT_INT_EQ(res->ndim, 2, "Result tensor should match input ndims");
  ASSERT_INT_EQ(res->total_size, 3,
                "Result tensor should match input total_sizes");

  ASSERT_INT_EQ(res->shape[0], 3, "");
  ASSERT_INT_EQ(res->shape[1], 1, "");

  ASSERT_INT_EQ(res->strides[0], 1, "");
  ASSERT_INT_EQ(res->strides[1], 1, "");

  ASSERT_DOUBLE_EQ(res->data[0], t->data[0] * 2.8f, EPSILON_VAL,
                   "Element at flat index 0 should equal input * scalar");
  ASSERT_DOUBLE_EQ(res->data[1], t->data[1] * 2.8f, EPSILON_VAL,
                   "Element at flat index 1 should equal input * scalar");
  ASSERT_DOUBLE_EQ(res->data[2], t->data[2] * 2.8f, EPSILON_VAL,
                   "Element at flat index 2 should equal input * scalar");

  matlib_tensor_free(t);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_scale_non_contiguous) {
  size_t shape[] = {1, 3, 1, 2};
  size_t axes[] = {2, 3, 1, 0};

  Tensor *t = matlib_tensor_rand(4, shape, -10.0f, 10.0f);
  Tensor *perm = matlib_tensor_permute(t, axes);

  Tensor *res = matlib_tensor_scale(perm, 4.2f);

  ASSERT(res->is_contiguous, "");

  ASSERT_DOUBLE_EQ(res->data[0], perm->data[0] * 4.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[1], perm->data[2] * 4.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[2], perm->data[4] * 4.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[3], perm->data[1] * 4.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[4], perm->data[3] * 4.2f, EPSILON_VAL, "");
  ASSERT_DOUBLE_EQ(res->data[5], perm->data[5] * 4.2f, EPSILON_VAL, "");

  matlib_tensor_free(t);
  matlib_tensor_free(perm);
  matlib_tensor_free(res);
}

CTEST(SUITE_NAME, test_tensor_sum_mixed_4d) {
  size_t shape[] = {1, 2, 1, 2};
  Tensor *t = matlib_tensor_create(4, shape);

  t->data[0] = 5.9f;
  t->data[1] = 0.0f;
  t->data[2] = -3.2f;
  t->data[3] = 9.6f;

  ASSERT_DOUBLE_EQ(matlib_tensor_sum(t), 12.3f, EPSILON_VAL,
                   "matlib_tensor_sum() call should return accumalated sum of "
                   "tensor elements");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_mean_mixed_3d) {
  size_t shape[] = {3, 2, 1};
  Tensor *t = matlib_tensor_create(3, shape);

  t->data[0] = 3.4f;
  t->data[1] = 8.2f;
  t->data[2] = -6.7f;
  t->data[3] = 0.0f;
  t->data[4] = 1.6f;
  t->data[5] = -0.8f;

  ASSERT_DOUBLE_EQ(matlib_tensor_mean(t), 0.95f, EPSILON_VAL,
                   "matlib_tensor_mean() call should return the mean of the "
                   "tensor elements");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_max_mixed_2d) {
  size_t shape[] = {1, 3};
  Tensor *t = matlib_tensor_create(2, shape);

  t->data[0] = -9.2f;
  t->data[1] = 0.0f;
  t->data[2] = 3.2f;

  ASSERT_DOUBLE_EQ(matlib_tensor_max(t), 3.2f, EPSILON_VAL,
                   "matlib_tensor_max() call should return the greatest "
                   "element in the tensor");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_max_negative_4d) {
  size_t shape[] = {2, 2, 1, 1};
  Tensor *t = matlib_tensor_create(4, shape);

  t->data[0] = -2.3f;
  t->data[1] = -8.1f;
  t->data[2] = -7.2f;
  t->data[3] = -0.6f;

  ASSERT_DOUBLE_EQ(matlib_tensor_max(t), -0.6f, EPSILON_VAL,
                   "matlib_tensor_max() call should return greatest element of "
                   "completely negative tensor");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_min_mixed_3d) {
  size_t shape[] = {1, 2, 2};
  Tensor *t = matlib_tensor_create(3, shape);

  t->data[0] = 5.2f;
  t->data[1] = -3.1f;
  t->data[2] = 0.0f;
  t->data[3] = 0.4f;

  ASSERT_DOUBLE_EQ(matlib_tensor_min(t), -3.1f, EPSILON_VAL,
                   "matlib_tensor_min() call should return the smallest "
                   "element in the tensor");

  matlib_tensor_free(t);
}

CTEST(SUITE_NAME, test_tensor_min_positive_2d) {
  size_t shape[] = {3, 1};
  Tensor *t = matlib_tensor_create(2, shape);

  t->data[0] = 10.4f;
  t->data[1] = 2.1f;
  t->data[2] = 4.8f;

  ASSERT_DOUBLE_EQ(matlib_tensor_min(t), 2.1f, EPSILON_VAL,
                   "matlib_tensor_min() call should return smallest element of "
                   "tensor where all elements are > 0");

  matlib_tensor_free(t);
}
