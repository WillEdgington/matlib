#include "matlib/tensor.h"
#include "matlib/random.h"
#include <stdlib.h>
#include <string.h>

#define ALIGNMENT_VAL 32

Tensor *matlib_tensor_create(size_t ndim, const size_t *shape) {
  if (ndim == 0) {
    return NULL;
  }

  Tensor *tensor = (Tensor *)malloc(sizeof(Tensor));
  if (tensor == NULL) {
    return NULL;
  }

  tensor->ndim = ndim;

  tensor->buffer = (TensorBuffer *)malloc(sizeof(TensorBuffer));
  tensor->shape = (size_t *)malloc(ndim * sizeof(size_t));
  tensor->strides = (size_t *)malloc(ndim * sizeof(size_t));

  if (tensor->buffer == NULL || tensor->shape == NULL ||
      tensor->strides == NULL) {
    free(tensor->buffer);
    free(tensor->shape);
    free(tensor->strides);
    free(tensor);
    return NULL;
  }

  // copy shape and calculate total_size (product of shape)
  size_t current_size = 1;
  for (size_t i = 0; i < ndim; i++) {
    tensor->shape[i] = shape[i];
    current_size *= shape[i];
  }
  tensor->total_size = current_size;

  if (current_size == 0) {
    free(tensor->buffer);
    free(tensor->shape);
    free(tensor->strides);
    free(tensor);
    return NULL;
  }

  // calculate strides
  // strides[i] = strides[i + 1] * shape[i + 1], where strides[ndim - 1] = 1
  if (ndim > 0) {
    tensor->strides[ndim - 1] = 1;
    for (int i = (int)ndim - 2; i >= 0; i--) {
      tensor->strides[i] = tensor->strides[i + 1] * tensor->shape[i + 1];
    }
  }

  // allocate 32-byte aligned data
  size_t alloc_size = tensor->total_size * sizeof(float);
  size_t rem = alloc_size % ALIGNMENT_VAL;
  alloc_size += rem == 0 ? 0 : ALIGNMENT_VAL - rem;

  tensor->buffer->data = (float *)aligned_alloc(ALIGNMENT_VAL, alloc_size);
  if (tensor->buffer->data == NULL) {
    free(tensor->buffer);
    free(tensor->shape);
    free(tensor->strides);
    free(tensor);
    return NULL;
  }

  tensor->buffer->refcount = 1;
  tensor->data = tensor->buffer->data;
  tensor->is_contiguous = true;

  return tensor;
}

void matlib_tensor_free(Tensor *tensor) {
  if (tensor != NULL) {
    free(tensor->shape);
    free(tensor->strides);

    tensor->buffer->refcount -= 1;
    if (tensor->buffer->refcount == 0) {
      free(tensor->buffer->data);
      free(tensor->buffer);
    }
    free(tensor);
  }
}

Tensor *matlib_tensor_zeros(size_t ndim, const size_t *shape) {
  Tensor *tensor = matlib_tensor_create(ndim, shape);
  if (tensor == NULL) {
    return NULL;
  }

  memset(tensor->data, 0, tensor->total_size * sizeof(float));

  return tensor;
}

Tensor *matlib_tensor_ones(size_t ndim, const size_t *shape) {
  Tensor *tensor = matlib_tensor_create(ndim, shape);
  if (tensor == NULL) {
    return NULL;
  }

  for (size_t i = 0; i < tensor->total_size; i++) {
    tensor->data[i] = 1.0f;
  }

  return tensor;
}

Tensor *matlib_tensor_rand(size_t ndim, const size_t *shape, float min,
                           float max) {
  Tensor *tensor = matlib_tensor_create(ndim, shape);
  if (tensor == NULL) {
    return NULL;
  }

  for (size_t i = 0; i < tensor->total_size; i++) {
    tensor->data[i] = matlib_random_uniform_float(min, max);
  }

  return tensor;
}

static size_t flatten_coords(const Tensor *tensor, const size_t *coords) {
  size_t flat_idx = coords[0] * tensor->strides[0];

  for (size_t i = 1; i < tensor->ndim; i++) {
    flat_idx += coords[i] * tensor->strides[i];
  }
  return flat_idx;
}

float matlib_tensor_get(const Tensor *tensor, const size_t *coords) {
  size_t flat_idx = flatten_coords(tensor, coords);
  return tensor->data[flat_idx];
}

void matlib_tensor_set(Tensor *tensor, const size_t *coords, float val) {
  size_t flat_idx = flatten_coords(tensor, coords);
  tensor->data[flat_idx] = val;
}

Tensor *matlib_tensor_copy(const Tensor *tensor) {
  // return a contiguous deep-copy of tensor
  const size_t ndim = tensor->ndim;
  const size_t *const shape = tensor->shape;

  Tensor *t_copy = matlib_tensor_create(ndim, shape);
  if (t_copy == NULL) {
    return NULL;
  }

  const size_t total_size = t_copy->total_size;
  const float *const orig_data = tensor->data;
  float *restrict copy_data = t_copy->data;

  if (tensor->is_contiguous) {
    memcpy(copy_data, orig_data, total_size * sizeof(float));
    return t_copy;
  }

  const size_t *const strides = tensor->strides;
  size_t coords[ndim];
  memset(coords, 0, sizeof(coords));

  size_t src_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    copy_data[dst_i] = orig_data[src_offset];

    for (int d = (int)ndim - 1; d >= 0; d--) {
      coords[d]++;
      src_offset += strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      src_offset -= coords[d] * strides[d];
      coords[d] = 0;
    }
  }

  return t_copy;
}

Tensor *matlib_tensor_contiguous(const Tensor *tensor) {
  // if not contiguous, make contiguous deep-copy
  if (!tensor->is_contiguous) {
    return matlib_tensor_copy(tensor);
  }

  // contiguous, create new view
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  new->ndim = tensor->ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(new->ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(new->ndim * sizeof(size_t));
  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  memcpy(new->shape, tensor->shape, new->ndim * sizeof(size_t));
  memcpy(new->strides, tensor->strides, new->ndim * sizeof(size_t));

  new->is_contiguous = true;
  return new;
}

Tensor *matlib_tensor_reshape(const Tensor *tensor, size_t new_ndim,
                              const size_t *new_shape) {
  if (new_ndim == 0) {
    return NULL;
  }

  size_t *shape = malloc(new_ndim * sizeof(size_t));
  size_t *strides = malloc(new_ndim * sizeof(size_t));
  if (shape == NULL || strides == NULL) {
    free(shape);
    free(strides);
    return NULL;
  }

  strides[new_ndim - 1] = 1;
  for (int i = (int)new_ndim - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * new_shape[i + 1];
  }

  size_t total_size = new_shape[0] * strides[0];
  if (total_size != tensor->total_size) {
    free(shape);
    free(strides);
    return NULL;
  }

  Tensor *new = matlib_tensor_contiguous(tensor);
  if (new == NULL) {
    free(shape);
    free(strides);
    return NULL;
  }

  free(new->shape);
  free(new->strides);

  new->ndim = new_ndim;
  new->total_size = total_size;
  new->strides = strides;
  new->shape = shape;

  memcpy(new->shape, new_shape, new_ndim * sizeof(size_t));

  return new;
}

bool check_contiguity(const size_t *shape, const size_t *strides, size_t ndim) {
  size_t expected = 1;
  for (size_t i = ndim; i > 0; i--) {
    const size_t idx = i - 1;
    if (shape[idx] == 1) {
      continue;
    }
    if (strides[idx] != expected) {
      return false;
    }
    expected *= shape[idx];
  }
  return true;
}

Tensor *matlib_tensor_permute(const Tensor *tensor, const size_t *axes) {
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  new->ndim = tensor->ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(new->ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(new->ndim * sizeof(size_t));
  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  for (size_t i = 0; i < tensor->ndim; i++) {
    new->shape[i] = tensor->shape[axes[i]];
    new->strides[i] = tensor->strides[axes[i]];
  }

  new->is_contiguous = check_contiguity(new->shape, new->strides, new->ndim);

  return new;
}

Tensor *matlib_tensor_transpose(const Tensor *tensor, size_t dim0,
                                size_t dim1) {
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  new->ndim = tensor->ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(new->ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(new->ndim * sizeof(size_t));

  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  memcpy(new->shape, tensor->shape, new->ndim * sizeof(size_t));
  const size_t tmp_shape = new->shape[dim0];
  new->shape[dim0] = new->shape[dim1];
  new->shape[dim1] = tmp_shape;

  memcpy(new->strides, tensor->strides, new->ndim * sizeof(size_t));
  const size_t tmp_stride = new->strides[dim0];
  new->strides[dim0] = new->strides[dim1];
  new->strides[dim1] = tmp_stride;

  new->is_contiguous = check_contiguity(new->shape, new->strides, new->ndim);

  return new;
}

Tensor *matlib_tensor_squeeze(const Tensor *tensor, size_t dim) {
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  bool can_squeeze = tensor->shape[dim] == 1;

  new->ndim = can_squeeze ? tensor->ndim - 1 : tensor->ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(new->ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(new->ndim * sizeof(size_t));

  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->is_contiguous = tensor->is_contiguous;
  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  if (can_squeeze && new->ndim != dim) {
    const size_t tail = new->ndim - dim;
    memcpy(new->shape, tensor->shape, dim * sizeof(size_t));
    memcpy(new->shape + dim, tensor->shape + dim + 1, tail * sizeof(size_t));

    memcpy(new->strides, tensor->strides, dim * sizeof(size_t));
    memcpy(new->strides + dim, tensor->strides + dim + 1,
           tail * sizeof(size_t));
  } else {
    memcpy(new->shape, tensor->shape, new->ndim * sizeof(size_t));

    memcpy(new->strides, tensor->strides, new->ndim * sizeof(size_t));
  }

  return new;
}

Tensor *matlib_tensor_squeeze_all(const Tensor *tensor) {
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  const size_t src_ndim = tensor->ndim;
  size_t ndim = src_ndim;
  for (size_t i = 0; i < src_ndim; i++) {
    if (tensor->shape[i] == 1) {
      ndim--;
    }
  }

  new->ndim = ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(ndim * sizeof(size_t));

  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->is_contiguous = tensor->is_contiguous;
  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  if (ndim < src_ndim) {
    size_t dst_i = 0;
    for (size_t i = 0; i < src_ndim; i++) {
      if (tensor->shape[i] == 1) {
        continue;
      }
      new->shape[dst_i] = tensor->shape[i];
      new->strides[dst_i] = tensor->strides[i];
      dst_i++;
    }
  } else {
    memcpy(new->shape, tensor->shape, ndim * sizeof(size_t));
    memcpy(new->strides, tensor->strides, ndim * sizeof(size_t));
  }

  return new;
}

Tensor *matlib_tensor_unsqueeze(const Tensor *tensor, size_t dim) {
  Tensor *new = (Tensor *)malloc(sizeof(Tensor));
  if (new == NULL) {
    return NULL;
  }

  const size_t src_ndim = tensor->ndim;
  const size_t new_ndim = src_ndim + 1;

  new->ndim = new_ndim;
  new->total_size = tensor->total_size;

  new->shape = (size_t *)malloc(new_ndim * sizeof(size_t));
  new->strides = (size_t *)malloc(new_ndim * sizeof(size_t));

  if (new->shape == NULL || new->strides == NULL) {
    free(new->shape);
    free(new->strides);
    free(new);
    return NULL;
  }

  new->is_contiguous = tensor->is_contiguous;
  new->buffer = tensor->buffer;
  new->buffer->refcount++;
  new->data = new->buffer->data;

  const size_t tail = new_ndim - dim - 1;
  memcpy(new->shape, tensor->shape, dim * sizeof(size_t));
  new->shape[dim] = 1;
  memcpy(new->shape + dim + 1, tensor->shape + dim, tail * sizeof(size_t));

  memcpy(new->strides, tensor->strides, dim * sizeof(size_t));
  memcpy(new->strides + dim + 1, tensor->strides + dim, tail * sizeof(size_t));
  new->strides[dim] = (dim == src_ndim) ? 1 : new->strides[dim + 1];

  return new;
}

Tensor *matlib_tensor_add(const Tensor *a, const Tensor *b) {
  const size_t ndim = a->ndim;
  const size_t *const shape = a->shape;

  Tensor *c = matlib_tensor_create(ndim, shape);
  if (c == NULL) {
    return NULL;
  }

  const size_t total_size = c->total_size;
  const float *const a_data = a->data;
  const float *const b_data = b->data;
  float *restrict c_data = c->data;

  // contiguous case
  if (a->is_contiguous && b->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      c_data[i] = a_data[i] + b_data[i];
    }
    return c;
  }

  const size_t *const a_strides = a->strides;
  const size_t *const b_strides = b->strides;

  size_t coords[c->ndim];
  memset(coords, 0, sizeof(coords));

  size_t a_offset = 0;
  size_t b_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    c_data[dst_i] = a_data[a_offset] + b_data[b_offset];

    // resolve offsets
    for (int d = (int)c->ndim - 1; d >= 0; d--) {
      coords[d]++;
      a_offset += a_strides[d];
      b_offset += b_strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      a_offset -= coords[d] * a_strides[d];
      b_offset -= coords[d] * b_strides[d];
      coords[d] = 0;
    }
  }

  return c;
}

Tensor *matlib_tensor_sub(const Tensor *a, const Tensor *b) {
  const size_t ndim = a->ndim;
  const size_t *const shape = a->shape;

  Tensor *c = matlib_tensor_create(ndim, shape);
  if (c == NULL) {
    return NULL;
  }

  const size_t total_size = c->total_size;
  const float *const a_data = a->data;
  const float *const b_data = b->data;
  float *restrict c_data = c->data;

  // contiguous case
  if (a->is_contiguous && b->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      c_data[i] = a_data[i] - b_data[i];
    }
    return c;
  }

  const size_t *const a_strides = a->strides;
  const size_t *const b_strides = b->strides;

  size_t coords[c->ndim];
  memset(coords, 0, sizeof(coords));

  size_t a_offset = 0;
  size_t b_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    c_data[dst_i] = a_data[a_offset] - b_data[b_offset];

    // resolve offsets
    for (int d = (int)c->ndim - 1; d >= 0; d--) {
      coords[d]++;
      a_offset += a_strides[d];
      b_offset += b_strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      a_offset -= coords[d] * a_strides[d];
      b_offset -= coords[d] * b_strides[d];
      coords[d] = 0;
    }
  }

  return c;
}

Tensor *matlib_tensor_mul_elementwise(const Tensor *a, const Tensor *b) {
  const size_t ndim = a->ndim;
  const size_t *const shape = a->shape;

  Tensor *c = matlib_tensor_create(ndim, shape);
  if (c == NULL) {
    return NULL;
  }

  const size_t total_size = c->total_size;
  const float *const a_data = a->data;
  const float *const b_data = b->data;
  float *restrict c_data = c->data;

  // contiguous case
  if (a->is_contiguous && b->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      c_data[i] = a_data[i] * b_data[i];
    }
    return c;
  }

  const size_t *const a_strides = a->strides;
  const size_t *const b_strides = b->strides;

  size_t coords[c->ndim];
  memset(coords, 0, sizeof(coords));

  size_t a_offset = 0;
  size_t b_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    c_data[dst_i] = a_data[a_offset] * b_data[b_offset];

    // resolve offsets
    for (int d = (int)c->ndim - 1; d >= 0; d--) {
      coords[d]++;
      a_offset += a_strides[d];
      b_offset += b_strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      a_offset -= coords[d] * a_strides[d];
      b_offset -= coords[d] * b_strides[d];
      coords[d] = 0;
    }
  }

  return c;
}

Tensor *matlib_tensor_add_scalar(const Tensor *tensor, float scalar) {
  const size_t ndim = tensor->ndim;
  const size_t *const shape = tensor->shape;

  Tensor *res = matlib_tensor_create(ndim, shape);
  if (res == NULL) {
    return NULL;
  }

  const size_t total_size = res->total_size;
  const float *const t_data = tensor->data;
  float *restrict res_data = res->data;

  if (tensor->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      res_data[i] = t_data[i] + scalar;
    }
    return res;
  }

  const size_t *const strides = tensor->strides;
  size_t coords[ndim];
  memset(coords, 0, sizeof(coords));

  size_t src_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    res_data[dst_i] = t_data[src_offset] + scalar;

    for (int d = (int)ndim - 1; d >= 0; d--) {
      coords[d]++;
      src_offset += strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      src_offset -= coords[d] * strides[d];
      coords[d] = 0;
    }
  }

  return res;
}

Tensor *matlib_tensor_sub_scalar(const Tensor *tensor, float scalar) {
  const size_t ndim = tensor->ndim;
  const size_t *const shape = tensor->shape;

  Tensor *res = matlib_tensor_create(ndim, shape);
  if (res == NULL) {
    return NULL;
  }

  const size_t total_size = res->total_size;
  const float *const t_data = tensor->data;
  float *restrict res_data = res->data;

  if (tensor->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      res_data[i] = t_data[i] - scalar;
    }
    return res;
  }

  const size_t *const strides = tensor->strides;
  size_t coords[ndim];
  memset(coords, 0, sizeof(coords));

  size_t src_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    res_data[dst_i] = t_data[src_offset] - scalar;

    for (int d = (int)ndim - 1; d >= 0; d--) {
      coords[d]++;
      src_offset += strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      src_offset -= coords[d] * strides[d];
      coords[d] = 0;
    }
  }

  return res;
}

Tensor *matlib_tensor_scale(const Tensor *tensor, float scalar) {
  const size_t ndim = tensor->ndim;
  const size_t *const shape = tensor->shape;

  Tensor *res = matlib_tensor_create(ndim, shape);
  if (res == NULL) {
    return NULL;
  }

  const size_t total_size = res->total_size;
  const float *const t_data = tensor->data;
  float *restrict res_data = res->data;

  if (tensor->is_contiguous) {
    for (size_t i = 0; i < total_size; i++) {
      res_data[i] = t_data[i] * scalar;
    }
    return res;
  }

  const size_t *const strides = tensor->strides;
  size_t coords[ndim];
  memset(coords, 0, sizeof(coords));

  size_t src_offset = 0;
  for (size_t dst_i = 0; dst_i < total_size; dst_i++) {
    res_data[dst_i] = t_data[src_offset] * scalar;

    for (int d = (int)ndim - 1; d >= 0; d--) {
      coords[d]++;
      src_offset += strides[d];

      if (coords[d] < shape[d]) {
        break;
      }

      src_offset -= coords[d] * strides[d];
      coords[d] = 0;
    }
  }

  return res;
}

float matlib_tensor_sum(const Tensor *tensor) {
  const size_t n = tensor->total_size;
  const float *restrict data = tensor->data;

  // unroll to eight
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;

  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 += data[i];
    acc1 += data[i + 1];
    acc2 += data[i + 2];
    acc3 += data[i + 3];
    acc4 += data[i + 4];
    acc5 += data[i + 5];
    acc6 += data[i + 6];
    acc7 += data[i + 7];
  }

  for (; i < n; i++) {
    acc0 += data[i];
  }

  return (acc0 + acc1) + (acc2 + acc3) + (acc4 + acc5) + (acc6 + acc7);
}

float matlib_tensor_mean(const Tensor *tensor) {
  return matlib_tensor_sum(tensor) / (float)tensor->total_size;
}

float matlib_tensor_max(const Tensor *tensor) {
  const size_t n = tensor->total_size;
  const float *restrict data = tensor->data;

  // unroll to eight
  float m0 = data[0];
  float m1 = data[0];
  float m2 = data[0];
  float m3 = data[0];
  float m4 = data[0];
  float m5 = data[0];
  float m6 = data[0];
  float m7 = data[0];

  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float v0 = data[i];
    const float v1 = data[i + 1];
    const float v2 = data[i + 2];
    const float v3 = data[i + 3];
    const float v4 = data[i + 4];
    const float v5 = data[i + 5];
    const float v6 = data[i + 6];
    const float v7 = data[i + 7];

    if (v0 > m0) {
      m0 = v0;
    }
    if (v1 > m1) {
      m1 = v1;
    }
    if (v2 > m2) {
      m2 = v2;
    }
    if (v3 > m3) {
      m3 = v3;
    }
    if (v4 > m4) {
      m4 = v4;
    }
    if (v5 > m5) {
      m5 = v5;
    }
    if (v6 > m6) {
      m6 = v6;
    }
    if (v7 > m7) {
      m7 = v7;
    }
  }

  float res = m0;
  if (m1 > res) {
    res = m1;
  }
  if (m2 > res) {
    res = m2;
  }
  if (m3 > res) {
    res = m3;
  }
  if (m4 > res) {
    res = m4;
  }
  if (m5 > res) {
    res = m5;
  }
  if (m6 > res) {
    res = m6;
  }
  if (m7 > res) {
    res = m7;
  }

  for (; i < n; i++) {
    if (data[i] > res) {
      res = data[i];
    }
  }

  return res;
}

float matlib_tensor_min(const Tensor *tensor) {
  const size_t n = tensor->total_size;
  const float *restrict data = tensor->data;

  // unroll to eight
  float m0 = data[0];
  float m1 = data[0];
  float m2 = data[0];
  float m3 = data[0];
  float m4 = data[0];
  float m5 = data[0];
  float m6 = data[0];
  float m7 = data[0];

  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float v0 = data[i];
    const float v1 = data[i + 1];
    const float v2 = data[i + 2];
    const float v3 = data[i + 3];
    const float v4 = data[i + 4];
    const float v5 = data[i + 5];
    const float v6 = data[i + 6];
    const float v7 = data[i + 7];

    if (v0 < m0) {
      m0 = v0;
    }
    if (v1 < m1) {
      m1 = v1;
    }
    if (v2 < m2) {
      m2 = v2;
    }
    if (v3 < m3) {
      m3 = v3;
    }
    if (v4 < m4) {
      m4 = v4;
    }
    if (v5 < m5) {
      m5 = v5;
    }
    if (v6 < m6) {
      m6 = v6;
    }
    if (v7 < m7) {
      m7 = v7;
    }
  }

  float res = m0;
  if (m1 < res) {
    res = m1;
  }
  if (m2 < res) {
    res = m2;
  }
  if (m3 < res) {
    res = m3;
  }
  if (m4 < res) {
    res = m4;
  }
  if (m5 < res) {
    res = m5;
  }
  if (m6 < res) {
    res = m6;
  }
  if (m7 < res) {
    res = m7;
  }

  for (; i < n; i++) {
    if (data[i] < res) {
      res = data[i];
    }
  }

  return res;
}
