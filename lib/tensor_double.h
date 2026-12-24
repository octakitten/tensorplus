#pragma once

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM 65535


__global__
void limit_tensor_double(unsigned int* size, double* src, double* lower_bound, double* upper_bound, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > upper_bound[0] && src[index] > (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (upper_bound[0] >= 0) {
                tmp40[block_index] = (((int)src[index]) % (int)((upper_bound[0] - lower_bound[0])) + lower_bound[0]);
            } else {
                tmp40[block_index] = (((int)src[index]) % (int)((upper_bound[0] - lower_bound[0])) - lower_bound[0]);
            }
        } else if (src[index] > upper_bound[0] && src[index] <= (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do a shift downwards by upperbound - lowerbound
            tmp40[block_index] = src[index] - (upper_bound[0] - lower_bound[0]);
        }
        if (src[index] <= upper_bound[0] && src[index] >= lower_bound[0]) {
            tmp40[block_index] = src[index];
            //do nothing
        } else if (src[index] < lower_bound[0] && src[index] >= (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do a shift upwards by upperbound - lowerbound
            tmp40[block_index] = src[index] + (upper_bound[0] - lower_bound[0]);
        } else if (src[index] < lower_bound[0] && src[index] < (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (lower_bound[0] >= 0) {
                tmp40[block_index] = (((int)src[index]) % (int)((upper_bound[0] - lower_bound[0])) + lower_bound[0]);
            } else {
                tmp40[block_index] = (((int)src[index]) % (int)((upper_bound[0] - lower_bound[0])) - lower_bound[0]);
            }
        } else {
            //printf("warning: unhandled double limiting operation\n");
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__
void vector_sort_tensor_double(unsigned int* size, double* src, double* vectors, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            tmp40[block_index] = src[(int)vectors[index]];
	    //printf("At index %d use vector %d to set to %d\n", index, vectors[index], src[vectors[index]]);
	} else {
	    tmp40[block_index] = src[(int)((int)vectors[index] % size[0])];
	}
    }
    __syncthreads();
    result[index] = tmp40[block_index];

}

__global__
void vector_add_tensor_double(unsigned int* size, double* src, double* other, double* vectors, double* result) {
    extern __shared__ double tmp40_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            tmp40_result[(long)vectors[block_index]] = src[index] + other[(int)vectors[index]];
	} else {
            tmp40_result[(long)vectors[block_index]] = src[index] + other[(int)((int)vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp40_result[block_index];
    }
}

__global__
void vector_sub_tensor_double(unsigned int* size, double* src, double* other, double* vectors, double* result) {
    extern __shared__ double tmp40_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            tmp40_result[(long)vectors[block_index]] = src[index] - other[(int)vectors[index]];
	} else {
            tmp40_result[(long)vectors[block_index]] = src[index] - other[(int)((int)vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp40_result[block_index];
    }
}

__global__
void vector_mul_tensor_double(unsigned int* size, double* src, double* other, double* vectors, double* result) {
    extern __shared__ double tmp40_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            tmp40_result[(long)vectors[block_index]] = src[index] * other[(int)vectors[index]];
	} else {
            tmp40_result[(long)vectors[block_index]] = src[index] * other[(int)((int)vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp40_result[block_index];
    }
}

__global__
void vector_div_tensor_double(unsigned int* size, double* src, double* other, double* vectors, double* result) {
    extern __shared__ double tmp40_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            tmp40_result[(long)vectors[block_index]] = src[index] / other[(int)vectors[index]];
	} else {
            tmp40_result[(long)vectors[block_index]] = src[index] / other[(int)((int)vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp40_result[block_index];
    }
}

__global__
void vector_gate_tensor_double(unsigned int* size, double* src, double* booleans, double* vectors, double* result) {
    extern __shared__ double tmp40_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if ((int)vectors[index] < size[0]) {
            if (booleans[index] >= 1) {
                tmp40_result[(long)vectors[block_index]] = src[(int)vectors[index]];
            } else {
		tmp40_result[(long)vectors[block_index]] = 0;
	    }
	} else {
            if (booleans[block_index] >= 1) {
                tmp40_result[(long)vectors[block_index] % size[0]] = src[(int)((int)vectors[index] % size[0])];
            } else {
		tmp40_result[(long)vectors[block_index] % size[0]] = 0;
	    }
	}
        __syncthreads();
        result[index] = tmp40_result[block_index];
    }
}

__global__
void set_tensor_double(unsigned int* size, double* src, unsigned int* index, double* value) {
    extern __shared__ double tmp40_result[];
    unsigned int dindex = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (dindex == index[0]) {
        tmp40_result[0] = value[0];
    }
    __syncthreads();
    src[index[0]] = value[0];
}
 
__global__ void get_tensor_value_double(unsigned int* size, double* src, unsigned int* index, double* result) {
    if (index[0] < size[0]) {
        result[0] = src[index[0]];
    }
    __syncthreads();
    //printf("Value gotten from within the kernel: %d\n", result[0]);
}

        
        
__global__ void zeros_tensor_double( unsigned int* size, double* data) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("Printing from within zeros tensor kernel! Index: %d\n", index);

    if (index < size[0]) {
        tmp40[block_index] = 0;
        //printf("setting to %d\n", value);
    }

    __syncthreads();
    data[index] = tmp40[0];
    //data[index] = tmp40[0];
}

__global__
void ones_tensor_double( unsigned int* size, double* data) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("printing from within ones tensor kernel!\n");
    if (index < size[0]) {
        tmp40[block_index] = 1;
        //printf("setting to %d\n", value);
    }
     __syncthreads();
    data[index] = tmp40[0];
}

__global__
void print_tensor_double( unsigned int* size, double* data) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = data[index];
        printf("index: %d, value: %d\n", index, tmp40[block_index]);
    }
    __syncthreads();
}
    

__global__
void fill_tensor_double( unsigned int* size, double* data, double* value) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = value[0];
        //printf("setting to %d\n", value[0]);
    }
    __syncthreads();
    data[index] = tmp40[0];
    //unsigned int stride = blockDim.x - 1;
    //printf("Thread index: %d\n", index);
    //printf("Stride: %d\n", stride);
    //for (unsigned int i = index; i < tensor->size[0]; i += stride) {
    //    tensor->data_double[i] = value;
    //    printf("Setting to %d\n", value);
    //}
}

__global__
void negate_tensor_double( unsigned int* size, double* data1, double* data3) {
    extern __shared__ double tmp401[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp401[block_index] = -data1[index];
    }
    __syncthreads();
    data3[index] = tmp401[block_index];
}

__global__
void add_tensor_double( unsigned int* size, double* data1, double* data2, double* data3) {
    extern __shared__ double tmp401[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp401[block_index] = data1[index] + data2[index];
    }
    __syncthreads();
    data3[index] = tmp401[block_index];
}

__global__
void sub_tensor_double( unsigned int* size, double* data1, double* data2, double* data3) {
    extern __shared__ double tmp401[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp401[block_index] = data1[index] - data2[index];
    }
    __syncthreads();
    data3[index] = tmp401[block_index];
}

__global__
void mul_tensor_double( unsigned int* size, double* data1, double* data2, double* data3) {
    extern __shared__ double tmp401[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp401[block_index] = data1[index] * data2[index];
    }
    __syncthreads();
    data3[index] = tmp401[block_index];
}

__global__
void div_tensor_double( unsigned int* size, double* data1, double* data2, double* data3) {
    extern __shared__ double tmp401[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp401[block_index] = data1[index] / data2[index];
    }
    __syncthreads();
    data3[index] = tmp401[block_index];
}

__global__
void add_scalar_tensor_double(unsigned int* size, double* src, double* value,  double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40_value[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    tmp40_value[0] = value[0];
//printf("printing from thread %d\n", index);
//printf("source value: %d\n", src[index]);
//printf("scalar value: %d\n", value[0]);
//printf("temp value: %d\n", tmp40_value[0]);
    if (index < size[0]) {
        tmp40[block_index] = src[index] + tmp40_value[0];
    }
//printf("temp output value: %d\n", tmp40[block_index]);
    __syncthreads();
    result[index] = tmp40[block_index];
//printf("actual output value: %d\n", result[index]);
}

__global__
void sub_scalar_tensor_double(unsigned int* size, double* src, double* value, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40val = value[0];
        tmp40[block_index] = src[index] - tmp40val;
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__
void mul_scalar_tensor_double(unsigned int* size, double* src, double* value, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40val = value[0];
        tmp40[block_index] = src[index] * tmp40val;
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__
void div_scalar_tensor_double(unsigned int* size, double* src, double* value, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
tmp40[block_index] = src[index];
        tmp40val = value[0];
        tmp40[block_index] = src[index] / tmp40val;
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__
void transpose_tensor_double(unsigned int* size, double* src, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        result[index] = src[size[0] - index - 1];
//printf("Printing from thread %d with value %d\n", index, result[index]);
    }
    __syncthreads();
    //result[index] = tmp40[block_index];
}

__global__
void sum_tensor_double( unsigned int* size, double* src, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp402[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = src[index];
        tmp402[block_index] = result[index];
        if (block_index % 2 == 0) {
            tmp402[(block_index / 2)] = tmp40[block_index] + tmp40[(block_index + 1)];
        }
    }
    __syncthreads();
    result[index] = tmp402[0];
}

__global__
void mean_tensor_double( unsigned int* size, double* src, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40val;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = src[index];
        tmp40val += tmp40[block_index];
    }
    __syncthreads();
    result[index] = tmp40val / size[0];
}
/**
__global__
void max_tensor(unsigned int* size, double* src, double* result) {
    extern __shared__ double tmp40[];
    extern __shared__ double tmp40val = result[0];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = src[index];
        if (tmp40[block_index] > ) {
            result[0] = src[index];
        }
    }
}

__global__
void min_tensor(unsigned int* size, double* src, double* result) {
    extern __shared__ double tmp40[];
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
void gradient_tensor_double(unsigned int* size, unsigned int* indices, double* src, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp40[block_index] = src[indices[index]] - src[index];
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__
void gate_tensor_double(unsigned int* size, double* src, double* bools, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (bools[index] == 0) {
            tmp40[block_index] = 0;
        } else {
    tmp40[block_index] = src[index];
}
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__ 
void lesser_tensor_double(unsigned int* size, double* src, double* other, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] < other[index]) {
            tmp40[block_index] = 1;
        } else {
            tmp40[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__ 
void greater_tensor_double(unsigned int* size, double* src, double* other, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > other[index]) {
            tmp40[block_index] = 1;
        } else {
            tmp40[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}


__global__ 
void lesser_equals_tensor_double(unsigned int* size, double* src, double* other, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] <= other[index]) {
            tmp40[block_index] = 1;
        } else {
            tmp40[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__ 
void greater_equals_tensor_double(unsigned int* size, double* src, double* other, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] >= other[index]) {
            tmp40[block_index] = 1;
        } else {
            tmp40[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

__global__ 
void equals_tensor_double(unsigned int* size, double* src, double* other, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] == other[index]) {
            tmp40[block_index] = 1;
        } else {
            tmp40[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp40[block_index];
}

bool check_size_double( Tensor* tensor,  Tensor* other) {
    if (tensor->size[0] != other->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_double) != sizeof(&other->data_double)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

/** extern "C" **/ bool check_size_3_double( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->size[0] != other->size[0] || tensor->size[0] != result->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_double) != sizeof(&other->data_double) || sizeof(&tensor->data_double) != sizeof(&result->data_double)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

int get_device_dim_double(unsigned int size) {
    return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

int get_device_dim_remainder_double(unsigned int size) {
    return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
}

__global__ void vector_resize_tensor_double(unsigned int* size_small, unsigned int* size_large, double* src, double* vectors, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
if ((int)vectors[index] < size_small[0]) {
            result[index] = src[(int)vectors[index]];
} else {
            result[index] = src[(int)((int)vectors[index] % size_small[0])];
}
    }
}

__global__ void tensor_enlarge_double(unsigned int* size_small, unsigned int* size_large, unsigned int* scale_factor, double* src, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
        result[index] = src[(int)(index/scale_factor[0])];
    }
}

__global__ void bilinear_interpolate_tensor_enlarge_double(unsigned int* size_small, unsigned int* dims_small, unsigned int* size_large, unsigned int* dims_large, double* scale_factor, double* sqrt2, double* src, double* result) {
    extern __shared__ double tmp40[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {

    }
}





/**
extern "C" void vector_logical_and_tensor_double(Tensor_double* src, Tensor_double* other, Tensor_double* vectors, Tensor_double* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_and_tensor_double_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(double)>>>(src->dims, src->data_double, other->data_double, vectors->data_double, result->data_double);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_or_tensor_double(Tensor_double* src, Tensor_double* other, Tensor_double* vectors, Tensor_double* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_or_tensor_double_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(double)>>>(src->dims, src->data_double, other->data_double, vectors->data_double, result->data_double);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_xor_tensor_double(Tensor_double* src, Tensor_double* other, Tensor_double* vectors, Tensor_double* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_xor_tensor_double_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(double)>>>(src->dims, src->data_double, other->data_double, vectors->data_double, result->data_double);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_nor_tensor_double(Tensor_double* src, Tensor_double* other, Tensor_double* vectors, Tensor_double* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_nor_tensor_double_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(double)>>>(src->dims, src->data_double, other->data_double, vectors->data_double, result->data_double);
    cudaDeviceSynchronize();
}

extern "C" void vector_gate_tensor_double(Tensor_double* src, Tensor_double* other, Tensor_double* vectors, Tensor_double* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_gate_tensor_double_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(double)>>>(src->dims, src->data_double, other->data_double, vectors->data_double, result->data_double);
    cudaDeviceSynchronize();
}
**/
