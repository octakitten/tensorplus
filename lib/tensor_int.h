#pragma once

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM 65535


__global__
void limit_tensor_int(unsigned int* size, int* src, int* lower_bound, int* upper_bound, int* result) {
    extern __shared__ int tmp3[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > upper_bound[0] && src[index] > (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (upper_bound[0] >= 0) {
                tmp3[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp3[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else if (src[index] > upper_bound[0] && src[index] <= (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do a shift downwards by upperbound - lowerbound
            tmp3[block_index] = src[index] - (upper_bound[0] - lower_bound[0]);
        }
        if (src[index] <= upper_bound[0] && src[index] >= lower_bound[0]) {
            tmp3[block_index] = src[index];
            //do nothing
        } else if (src[index] < lower_bound[0] && src[index] >= (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do a shift upwards by upperbound - lowerbound
            tmp3[block_index] = src[index] + (upper_bound[0] - lower_bound[0]);
        } else if (src[index] < lower_bound[0] && src[index] < (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (lower_bound[0] >= 0) {
                tmp3[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp3[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else {
            //printf("warning: unhandled int limiting operation\n");
        }
    }
    __syncthreads();
    result[index] = tmp3[block_index];
}

__global__
void vector_sort_tensor_int(unsigned int* size, int* src, int* vectors, int* result) {
    extern __shared__ int tmp3[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp3[block_index] = src[vectors[index]];
	    //printf("At index %d use vector %d to set to %d\n", index, vectors[index], src[vectors[index]]);
	} else {
	    tmp3[block_index] = src[(vectors[index] % size[0])];
	}
    }
    __syncthreads();
    result[index] = tmp3[block_index];

}

__global__
void vector_add_tensor_int(unsigned int* size, int* src, int* other, int* vectors, int* result) {
    extern __shared__ int tmp_result2[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result2[vectors[block_index]] = src[index] + other[vectors[index]];
	} else {
            tmp_result2[vectors[block_index]] = src[index] + other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result2[block_index];
    }
}

__global__
void vector_sub_tensor_int(unsigned int* size, int* src, int* other, int* vectors, int* result) {
    extern __shared__ int tmp_result3[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result3[vectors[block_index]] = src[index] - other[vectors[index]];
	} else {
            tmp_result3[vectors[block_index]] = src[index] - other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result3[block_index];
    }
}

__global__
void vector_mul_tensor_int(unsigned int* size, int* src, int* other, int* vectors, int* result) {
    extern __shared__ int tmp_result2[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result2[vectors[block_index]] = src[index] * other[vectors[index]];
	} else {
            tmp_result2[vectors[block_index]] = src[index] * other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result2[block_index];
    }
}

__global__
void vector_div_tensor_int(unsigned int* size, int* src, int* other, int* vectors, int* result) {
    extern __shared__ int tmp_result3[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result3[vectors[block_index]] = src[index] / other[vectors[index]];
	} else {
            tmp_result3[vectors[block_index]] = src[index] / other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result3[block_index];
    }
}

__global__
void vector_gate_tensor_int(unsigned int* size, int* src, int* booleans, int* vectors, int* result) {
    extern __shared__ int tmp_result4[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            if (booleans[index] >= 1) {
                tmp_result4[vectors[block_index]] = src[vectors[index]];
            } else {
		tmp_result4[vectors[block_index]] = 0;
	    }
	} else {
            if (booleans[block_index] >= 1) {
                tmp_result4[vectors[block_index] % size[0]] = src[(vectors[index] % size[0])];
            } else {
		tmp_result4[vectors[block_index] % size[0]] = 0;
	    }
	}
        __syncthreads();
        result[index] = tmp_result4[block_index];
    }
}

__global__
void set_tensor_int(unsigned int* size, int* src, unsigned int* index, int* value) {
    extern __shared__ int tmp_result4[];
    unsigned int dindex = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp_result4[block_index] = value[0];
    }
    __syncthreads();
    src[index[0]] = tmp_result4[block_index];
}
 
__global__ void get_tensor_value_int(unsigned int* size, int* src, unsigned int* index, int* result) {
    if (index[0] < size[0]) {
        result[0] = src[index[0]];
    }
    __syncthreads();
    //printf("Value gotten from within the kernel: %d\n", result[0]);
}

        
        
__global__ void zeros_tensor_int( unsigned int* size, int* data) {
    extern __shared__ int tmp4[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("Printing from within zeros tensor kernel! Index: %d\n", index);

    if (index < size[0]) {
        tmp4[block_index] = 0;
        //printf("setting to %d\n", value);
    }

    __syncthreads();
    data[index] = tmp4[0];
    //data[index] = tmp[0];
}

__global__
void ones_tensor_int( unsigned int* size, int* data) {
    extern __shared__ int tmp5[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("printing from within ones tensor kernel!\n");
    if (index < size[0]) {
        tmp5[block_index] = 1;
        //printf("setting to %d\n", value);
    }
     __syncthreads();
    data[index] = tmp5[0];
}

__global__
void print_tensor_int( unsigned int* size, int* data) {
    extern __shared__ int tmp6[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp6[block_index] = data[index];
        printf("index: %d, value: %d\n", index, tmp6[block_index]);
    }
    __syncthreads();
}
    

__global__
void fill_tensor_int( unsigned int* size, int* data, int* value) {
    extern __shared__ int tmp7[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp7[block_index] = value[0];
        //printf("setting to %d\n", value[0]);
    }
    __syncthreads();
    data[index] = tmp7[0];
    //unsigned int stride = blockDim.x - 1;
    //printf("Thread index: %d\n", index);
    //printf("Stride: %d\n", stride);
    //for (unsigned int i = index; i < tensor->size[0]; i += stride) {
    //    tensor->data_int[i] = value;
    //    printf("Setting to %d\n", value);
    //}
}

__global__
void negate_tensor_int( unsigned int* size, int* data1, int* data3) {
    extern __shared__ int tmp11[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp11[block_index] = -data1[index];
    }
    __syncthreads();
    data3[index] = tmp11[block_index];
}

__global__
void add_tensor_int( unsigned int* size, int* data1, int* data2, int* data3) {
    extern __shared__ int tmp11[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp11[block_index] = data1[index] + data2[index];
    }
    __syncthreads();
    data3[index] = tmp11[block_index];
}

__global__
void sub_tensor_int( unsigned int* size, int* data1, int* data2, int* data3) {
    extern __shared__ int tmp30[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp30[block_index] = data1[index] - data2[index];
    }
    __syncthreads();
    data3[index] = tmp30[block_index];
}

__global__
void mul_tensor_int( unsigned int* size, int* data1, int* data2, int* data3) {
    extern __shared__ int tmp31[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp31[block_index] = data1[index] * data2[index];
    }
    __syncthreads();
    data3[index] = tmp31[block_index];
}

__global__
void div_tensor_int( unsigned int* size, int* data1, int* data2, int* data3) {
    extern __shared__ int tmp32[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp32[block_index] = data1[index] / data2[index];
    }
    __syncthreads();
    data3[index] = tmp32[block_index];
}

__global__
void add_scalar_tensor_int(unsigned int* size, int* src, int* value,  int* result) {
    extern __shared__ int tmp12[];
    extern __shared__ int tmp_value1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    tmp_value1[0] = value[0];
//printf("printing from thread %d\n", index);
//printf("source value: %d\n", src[index]);
//printf("scalar value: %d\n", value[0]);
//printf("temp value: %d\n", tmp_value[0]);
    if (index < size[0]) {
        tmp12[block_index] = src[index] + tmp_value1[0];
    }
//printf("temp output value: %d\n", tmp[block_index]);
    __syncthreads();
    result[index] = tmp12[block_index];
//printf("actual output value: %d\n", result[index]);
}

__global__
void sub_scalar_tensor_int(unsigned int* size, int* src, int* value, int* result) {
    extern __shared__ int tmp13[];
    extern __shared__ int tmpval1;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmpval1 = value[0];
        tmp13[block_index] = src[index] - tmpval1;
    }
    __syncthreads();
    result[index] = tmp13[block_index];
}

__global__
void mul_scalar_tensor_int(unsigned int* size, int* src, int* value, int* result) {
    extern __shared__ int tmp14[];
    extern __shared__ int tmpval1;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmpval1 = value[0];
        tmp14[block_index] = src[index] * tmpval1;
    }
    __syncthreads();
    result[index] = tmp14[block_index];
}

__global__
void div_scalar_tensor_int(unsigned int* size, int* src, int* value, int* result) {
    extern __shared__ int tmp15[];
    extern __shared__ int tmpval1;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmpval1 = value[0];
        tmp15[block_index] = src[index] / tmpval1;
    }
    __syncthreads();
    result[index] = tmp15[block_index];
}

__global__
void transpose_tensor_int(unsigned int* size, int* src, int* result) {
    extern __shared__ int tmp16[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        result[index] = src[size[0] - index - 1];
//printf("Printing from thread %d with value %d\n", index, result[index]);
    }
    __syncthreads();
    //result[index] = tmp[block_index];
}

__global__
void sum_tensor_int( unsigned int* size, int* src, int* result) {
    extern __shared__ int tmp17[];
    extern __shared__ int tmp18[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp17[block_index] = src[index];
        tmp18[block_index] = result[index];
        if (block_index % 2 == 0) {
            tmp18[(block_index / 2)] = tmp17[block_index] + tmp17[(block_index + 1)];
        }
    }
    __syncthreads();
    result[index] = tmp18[0];
}

__global__
void mean_tensor_int( unsigned int* size, int* src, int* result) {
    extern __shared__ int tmp19[];
    extern __shared__ int tmpval1;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp19[block_index] = src[index];
        tmpval1 += tmp19[block_index];
    }
    __syncthreads();
    result[index] = tmpval1 / size[0];
}
/**
__global__
void max_tensor(unsigned int* size, int* src, int* result) {
    extern __shared__ int tmp[];
    extern __shared__ int tmpval1 = result[0];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = src[index];
        if (tmp[block_index] > ) {
            result[0] = src[index];
        }
    }
}

__global__
void min_tensor(unsigned int* size, int* src, int* result) {
    extern __shared__ int tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] < result[0]) {
            result[0] = src[index];
        }
    }
}
**/

__global__
void gradient_tensor_int(unsigned int* size, unsigned int* indices, int* src, int* result) {
    extern __shared__ int tmp20[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp20[block_index] = src[indices[index]] - src[index];
    }
    __syncthreads();
    result[index] = tmp20[block_index];
}

__global__
void gate_tensor_int(unsigned int* size, int* src, int* bools, int* result) {
    extern __shared__ int tmp21[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (bools[index] == 0) {
            tmp21[block_index] = 0;
        } else {
        tmp21[block_index] = src[index];
        }
    }
    __syncthreads();
    result[index] = tmp21[block_index];
}

__global__ 
void lesser_tensor_int(unsigned int* size, int* src, int* other, int* result) {
    extern __shared__ int tmp22[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] < other[index]) {
            tmp22[block_index] = 1;
        } else {
            tmp22[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp22[block_index];
}

__global__ 
void greater_tensor_int(unsigned int* size, int* src, int* other, int* result) {
    extern __shared__ int tmp23[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > other[index]) {
            tmp23[block_index] = 1;
        } else {
            tmp23[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp23[block_index];
}


__global__ 
void lesser_equals_tensor_int(unsigned int* size, int* src, int* other, int* result) {
    extern __shared__ int tmp24[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] <= other[index]) {
            tmp24[block_index] = 1;
        } else {
            tmp24[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp24[block_index];
}

__global__ 
void greater_equals_tensor_int(unsigned int* size, int* src, int* other, int* result) {
    extern __shared__ int tmp25[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] >= other[index]) {
            tmp25[block_index] = 1;
        } else {
            tmp25[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp25[block_index];
}

__global__ 
void equals_tensor_int(unsigned int* size, int* src, int* other, int* result) {
    extern __shared__ int tmp26[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] == other[index]) {
            tmp26[block_index] = 1;
        } else {
            tmp26[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp26[block_index];
}

bool check_size_int( Tensor* tensor,  Tensor* other) {
    if (tensor->size[0] != other->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_int) != sizeof(&other->data_int)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

/** extern "C" **/ bool check_size_3_int( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->size[0] != other->size[0] || tensor->size[0] != result->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_int) != sizeof(&other->data_int) || sizeof(&tensor->data_int) != sizeof(&result->data_int)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

int get_device_dim_int(unsigned int size) {
    return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

int get_device_dim_remainder_int(unsigned int size) {
    return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
}

__global__ void vector_resize_tensor_int(unsigned int* size_small, unsigned int* size_large, int* src, int* vectors, int* result) {
    extern __shared__ int tmp27[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
if (vectors[index] < size_small[0]) {
            result[index] = src[vectors[index]];
} else {
            result[index] = src[(vectors[index] % size_small[0])];
}
    }
}

__global__ void tensor_enlarge_int(unsigned int* size_small, unsigned int* size_large, unsigned int* scale_factor, int* src, int* result) {
    extern __shared__ int tmp28[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
        result[index] = src[int(index/scale_factor[0])];
    }
}

__global__ void bilinear_interpolate_tensor_enlarge_int(unsigned int* size_small, unsigned int* dims_small, unsigned int* size_large, unsigned int* dims_large, double* scale_factor, double* sqrt2, int* src, int* result) {
    extern __shared__ int tmp29[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {

    }
}





/**
extern "C" void vector_logical_and_tensor_int(Tensor_int* src, Tensor_int* other, Tensor_int* vectors, Tensor_int* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_and_tensor_int_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(int)>>>(src->dims, src->data_int, other->data_int, vectors->data_int, result->data_int);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_or_tensor_int(Tensor_int* src, Tensor_int* other, Tensor_int* vectors, Tensor_int* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_or_tensor_int_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(int)>>>(src->dims, src->data_int, other->data_int, vectors->data_int, result->data_int);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_xor_tensor_int(Tensor_int* src, Tensor_int* other, Tensor_int* vectors, Tensor_int* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_xor_tensor_int_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(int)>>>(src->dims, src->data_int, other->data_int, vectors->data_int, result->data_int);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_nor_tensor_int(Tensor_int* src, Tensor_int* other, Tensor_int* vectors, Tensor_int* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_nor_tensor_int_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(int)>>>(src->dims, src->data_int, other->data_int, vectors->data_int, result->data_int);
    cudaDeviceSynchronize();
}

extern "C" void vector_gate_tensor_int(Tensor_int* src, Tensor_int* other, Tensor_int* vectors, Tensor_int* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_gate_tensor_int_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(int)>>>(src->dims, src->data_int, other->data_int, vectors->data_int, result->data_int);
    cudaDeviceSynchronize();
}
**/
