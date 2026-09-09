//
// Created by sc on 3/7/26.
//

#ifndef AMOEBA_INIT_H
#define AMOEBA_INIT_H

void randint_host(float* data, int lower, int upper, size_t numel);

void randn_host(float* data, size_t numel);

void ones_host(float* data, size_t numel);

void zeros_host(float* data, size_t numel);

void index_host(float* parent_data, float* child_data, size_t numel, int offset);

void noncontiguous_index_host(const int* shape, const int* strides, int ndim, float* parent_data, float* child_data, size_t numel, int offset);

#endif //AMOEBA_INIT_H