#ifndef MATLIB_TENSOR_H
#define MATLIB_TENSOR_H

#include <stdbool.h>
#include <stddef.h>

typedef struct {
  size_t refcount;
  float *data;
} TensorBuffer;

typedef struct {
  size_t ndim;
  size_t total_size;
  TensorBuffer *buffer;
  size_t *shape;
  size_t *strides;
  float *data;
  bool is_contiguous;
} Tensor;

Tensor *matlib_tensor_create(size_t ndim, const size_t *shape);
void matlib_tensor_free(Tensor *tensor);

Tensor *matlib_tensor_zeros(size_t ndim, const size_t *shape);
Tensor *matlib_tensor_ones(size_t ndim, const size_t *shape);
Tensor *matlib_tensor_rand(size_t ndim, const size_t *shape, float min,
                           float max);

float matlib_tensor_get(const Tensor *tensor, const size_t *coords);
void matlib_tensor_set(Tensor *tensor, const size_t *coords, float val);

Tensor *matlib_tensor_copy(const Tensor *tensor);
Tensor *matlib_tensor_contiguous(const Tensor *tensor);

Tensor *matlib_tensor_reshape(const Tensor *tensor, size_t new_ndim,
                              const size_t *new_shape);

Tensor *matlib_tensor_permute(const Tensor *tensor, const size_t *axes);
Tensor *matlib_tensor_transpose(const Tensor *tensor, size_t dim0, size_t dim1);

Tensor *matlib_tensor_squeeze(const Tensor *tensor, size_t dim);
Tensor *matlib_tensor_squeeze_all(const Tensor *tensor);
Tensor *matlib_tensor_unsqueeze(const Tensor *tensor, size_t dim);

Tensor *matlib_tensor_add(const Tensor *a, const Tensor *b);
Tensor *matlib_tensor_sub(const Tensor *a, const Tensor *b);
Tensor *matlib_tensor_mul_elementwise(const Tensor *a, const Tensor *b);

Tensor *matlib_tensor_add_scalar(const Tensor *tensor, float scalar);
Tensor *matlib_tensor_sub_scalar(const Tensor *tensor, float scalar);
Tensor *matlib_tensor_scale(const Tensor *tensor, float scalar);

float matlib_tensor_sum(const Tensor *tensor);
float matlib_tensor_mean(const Tensor *tensor);
float matlib_tensor_max(const Tensor *tensor);
float matlib_tensor_min(const Tensor *tensor);

#endif
