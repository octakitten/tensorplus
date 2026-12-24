#pragma once

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM 65535


__global__
void limit_tensor_long(unsigned int* size, long* src, long* lower_bound, long* upper_bound, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > upper_bound[0] && src[index] > (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (upper_bound[0] >= 0) {
                tmp50[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp50[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else if (src[index] > upper_bound[0] && src[index] <= (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do a shift downwards by upperbound - lowerbound
            tmp50[block_index] = src[index] - (upper_bound[0] - lower_bound[0]);
        }
        if (src[index] <= upper_bound[0] && src[index] >= lower_bound[0]) {
            tmp50[block_index] = src[index];
            //do nothing
        } else if (src[index] < lower_bound[0] && src[index] >= (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do a shift upwards by upperbound - lowerbound
            tmp50[block_index] = src[index] + (upper_bound[0] - lower_bound[0]);
        } else if (src[index] < lower_bound[0] && src[index] < (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (lower_bound[0] >= 0) {
                tmp50[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp50[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else {
            //printf("warning: unhandled long int limiting operation\n");
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}


__global__
void vector_sort_tensor_long(unsigned int* size, long* src, long* vectors, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp50[block_index] = src[vectors[index]];
	    //printf("At index %d use vector %d to set to %d\n", index, vectors[index], src[vectors[index]]);
	} else {
	    tmp50[block_index] = src[(vectors[index] % size[0])];
	}
    }
    __syncthreads();
    result[index] = tmp50[block_index];

}

__global__
void vector_add_tensor_long(unsigned int* size, long* src, long* other, long* vectors, long* result) {
    extern __shared__ long tmp50_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp50_result[vectors[block_index]] = src[index] + other[vectors[index]];
	} else {
            tmp50_result[vectors[block_index]] = src[index] + other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp50_result[block_index];
    }
}

__global__
void vector_sub_tensor_long(unsigned int* size, long* src, long* other, long* vectors, long* result) {
    extern __shared__ long tmp50_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp50_result[vectors[block_index]] = src[index] - other[vectors[index]];
	} else {
            tmp50_result[vectors[block_index]] = src[index] - other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp50_result[block_index];
    }
}

__global__
void vector_mul_tensor_long(unsigned int* size, long* src, long* other, long* vectors, long* result) {
    extern __shared__ long tmp50_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp50_result[vectors[block_index]] = src[index] * other[vectors[index]];
	} else {
            tmp50_result[vectors[block_index]] = src[index] * other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp50_result[block_index];
    }
}

__global__
void vector_div_tensor_long(unsigned int* size, long* src, long* other, long* vectors, long* result) {
    extern __shared__ long tmp50_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp50_result[vectors[block_index]] = src[index] / other[vectors[index]];
	} else {
            tmp50_result[vectors[block_index]] = src[index] / other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp50_result[block_index];
    }
}

__global__
void vector_gate_tensor_long(unsigned int* size, long* src, long* booleans, long* vectors, long* result) {
    extern __shared__ long tmp50_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            if (booleans[index] >= 1) {
                tmp50_result[vectors[block_index]] = src[vectors[index]];
            } else {
		tmp50_result[vectors[block_index]] = 0;
	    }
	} else {
            if (booleans[block_index] >= 1) {
                tmp50_result[vectors[block_index] % size[0]] = src[(vectors[index] % size[0])];
            } else {
		tmp50_result[vectors[block_index] % size[0]] = 0;
	    }
	}
        __syncthreads();
        result[index] = tmp50_result[block_index];
    }
}

__global__
void set_tensor_long(unsigned int* size, long* src, unsigned int* index, long* value) {
    extern __shared__ long tmp50_result[];
    unsigned int dindex = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (dindex < size[0]) {
        tmp50[block_index] = value[0];
    }
    __syncthreads();
    src[index[0]] = tmp50[block_index];
}
 
__global__ void get_tensor_value_long(unsigned int* size, long* src, unsigned int* index, long* result) {
    if (index[0] < size[0]) {
        result[0] = src[index[0]];
    }
    __syncthreads();
    //printf("Value gotten from within the kernel: %d\n", result[0]);
}

        
        
__global__ void zeros_tensor_long( unsigned int* size, long* data) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("Printing from within zeros tensor kernel! Index: %d\n", index);

    if (index < size[0]) {
        tmp50[block_index] = 0;
        //printf("setting to %d\n", value);
    }

    __syncthreads();
    data[index] = tmp50[0];
    //data[index] = tmp50[0];
}

__global__
void ones_tensor_long( unsigned int* size, long* data) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("printing from within ones tensor kernel!\n");
    if (index < size[0]) {
        tmp50[block_index] = 1;
        //printf("setting to %d\n", value);
    }
     __syncthreads();
    data[index] = tmp50[0];
}

__global__
void print_tensor_long( unsigned int* size, long* data) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = data[index];
        printf("index: %d, value: %d\n", index, tmp50[block_index]);
    }
    __syncthreads();
}
    

__global__
void fill_tensor_long( unsigned int* size, long* data, long* value) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = value[0];
        //printf("setting to %d\n", value[0]);
    }
    __syncthreads();
    data[index] = tmp50[0];
    //unsigned int stride = blockDim.x - 1;
    //printf("Thread index: %d\n", index);
    //printf("Stride: %d\n", stride);
    //for (unsigned int i = index; i < tensor->size[0]; i += stride) {
    //    tensor->data_long[i] = value;
    //    printf("Setting to %d\n", value);
    //}
}

__global__
void negate_tensor_long( unsigned int* size, long* data1, long* data3) {
    extern __shared__ long tmp501[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp501[block_index] = -data1[index];
    }
    __syncthreads();
    data3[index] = tmp501[block_index];
}

__global__
void add_tensor_long( unsigned int* size, long* data1, long* data2, long* data3) {
    extern __shared__ long tmp501[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp501[block_index] = data1[index] + data2[index];
    }
    __syncthreads();
    data3[index] = tmp501[block_index];
}

__global__
void sub_tensor_long( unsigned int* size, long* data1, long* data2, long* data3) {
    extern __shared__ long tmp501[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp501[block_index] = data1[index] - data2[index];
    }
    __syncthreads();
    data3[index] = tmp501[block_index];
}

__global__
void mul_tensor_long( unsigned int* size, long* data1, long* data2, long* data3) {
    extern __shared__ long tmp501[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp501[block_index] = data1[index] * data2[index];
    }
    __syncthreads();
    data3[index] = tmp501[block_index];
}

__global__
void div_tensor_long( unsigned int* size, long* data1, long* data2, long* data3) {
    extern __shared__ long tmp501[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp501[block_index] = data1[index] / data2[index];
    }
    __syncthreads();
    data3[index] = tmp501[block_index];
}

__global__
void add_scalar_tensor_long(unsigned int* size, long* src, long* value,  long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50_value[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    tmp50_value[0] = value[0];
//printf("printing from thread %d\n", index);
//printf("source value: %d\n", src[index]);
//printf("scalar value: %d\n", value[0]);
//printf("temp value: %d\n", tmp50_value[0]);
    if (index < size[0]) {
        tmp50[block_index] = src[index] + tmp50_value[0];
    }
//printf("temp output value: %d\n", tmp50[block_index]);
    __syncthreads();
    result[index] = tmp50[block_index];
//printf("actual output value: %d\n", result[index]);
}

__global__
void sub_scalar_tensor_long(unsigned int* size, long* src, long* value, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50val = value[0];
        tmp50[block_index] = src[index] - tmp50val;
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__
void mul_scalar_tensor_long(unsigned int* size, long* src, long* value, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50val = value[0];
        tmp50[block_index] = src[index] * tmp50val;
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__
void div_scalar_tensor_long(unsigned int* size, long* src, long* value, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
tmp50[block_index] = src[index];
        tmp50val = value[0];
        tmp50[block_index] = src[index] / tmp50val;
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__
void transpose_tensor_long(unsigned int* size, long* src, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        result[index] = src[size[0] - index - 1];
//printf("Printing from thread %d with value %d\n", index, result[index]);
    }
    __syncthreads();
    //result[index] = tmp50[block_index];
}

__global__
void sum_tensor_long( unsigned int* size, long* src, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp502[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = src[index];
        tmp502[block_index] = result[index];
        if (block_index % 2 == 0) {
            tmp502[(block_index / 2)] = tmp50[block_index] + tmp50[(block_index + 1)];
        }
    }
    __syncthreads();
    result[index] = tmp502[0];
}

__global__
void mean_tensor_long( unsigned int* size, long* src, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = src[index];
        tmp50val += tmp50[block_index];
    }
    __syncthreads();
    result[index] = tmp50val / size[0];
}
/**
__global__
void max_tensor(unsigned int* size, long* src, long* result) {
    extern __shared__ long tmp50[];
    extern __shared__ long tmp50val = result[0];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = src[index];
        if (tmp50[block_index] > ) {
            result[0] = src[index];
        }
    }
}

__global__
void min_tensor(unsigned int* size, long* src, long* result) {
    extern __shared__ long tmp50[];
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
void gradient_tensor_long(unsigned int* size, unsigned int* indices, long* src, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp50[block_index] = src[indices[index]] - src[index];
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__
void gate_tensor_long(unsigned int* size, long* src, long* bools, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (bools[index] == 0) {
            tmp50[block_index] = 0;
        } else {
    tmp50[block_index] = src[index];
}
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__ 
void lesser_tensor_long(unsigned int* size, long* src, long* other, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] < other[index]) {
            tmp50[block_index] = 1;
        } else {
            tmp50[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__ 
void greater_tensor_long(unsigned int* size, long* src, long* other, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > other[index]) {
            tmp50[block_index] = 1;
        } else {
            tmp50[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}


__global__ 
void lesser_equals_tensor_long(unsigned int* size, long* src, long* other, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] <= other[index]) {
            tmp50[block_index] = 1;
        } else {
            tmp50[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__ 
void greater_equals_tensor_long(unsigned int* size, long* src, long* other, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] >= other[index]) {
            tmp50[block_index] = 1;
        } else {
            tmp50[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

__global__ 
void equals_tensor_long(unsigned int* size, long* src, long* other, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] == other[index]) {
            tmp50[block_index] = 1;
        } else {
            tmp50[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp50[block_index];
}

bool check_size_long( Tensor* tensor,  Tensor* other) {
    if (tensor->size[0] != other->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_long) != sizeof(&other->data_long)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

/** extern "C" **/ bool check_size_3_long( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->size[0] != other->size[0] || tensor->size[0] != result->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_long) != sizeof(&other->data_long) || sizeof(&tensor->data_long) != sizeof(&result->data_long)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

int get_device_dim_long(unsigned int size) {
    return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

int get_device_dim_remainder_long(unsigned int size) {
    return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
}

__global__ void vector_resize_tensor_long(unsigned int* size_small, unsigned int* size_large, long* src, long* vectors, long* result) {
    extern __shared__ long tmp50[];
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

__global__ void tensor_enlarge_long(unsigned int* size_small, unsigned int* size_large, unsigned int* scale_factor, long* src, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
        result[index] = src[int(index/scale_factor[0])];
    }
}

__global__ void bilinear_interpolate_tensor_enlarge_long(unsigned int* size_small, unsigned int* dims_small, unsigned int* size_large, unsigned int* dims_large, double* scale_factor, double* sqrt2, long* src, long* result) {
    extern __shared__ long tmp50[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {

    }
}





/**
extern "C" void vector_logical_and_tensor_long(Tensor_long* src, Tensor_long* other, Tensor_long* vectors, Tensor_long* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_and_tensor_long_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(long)>>>(src->dims, src->data_long, other->data_long, vectors->data_long, result->data_long);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_or_tensor_long(Tensor_long* src, Tensor_long* other, Tensor_long* vectors, Tensor_long* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_or_tensor_long_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(long)>>>(src->dims, src->data_long, other->data_long, vectors->data_long, result->data_long);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_xor_tensor_long(Tensor_long* src, Tensor_long* other, Tensor_long* vectors, Tensor_long* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_xor_tensor_long_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(long)>>>(src->dims, src->data_long, other->data_long, vectors->data_long, result->data_long);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_nor_tensor_long(Tensor_long* src, Tensor_long* other, Tensor_long* vectors, Tensor_long* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_nor_tensor_long_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(long)>>>(src->dims, src->data_long, other->data_long, vectors->data_long, result->data_long);
    cudaDeviceSynchronize();
}

extern "C" void vector_gate_tensor_long(Tensor_long* src, Tensor_long* other, Tensor_long* vectors, Tensor_long* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_gate_tensor_long_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(long)>>>(src->dims, src->data_long, other->data_long, vectors->data_long, result->data_long);
    cudaDeviceSynchronize();
}
**/
