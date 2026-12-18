#pragma once

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM 65535

__global__
void limit_tensor_short(unsigned int* size, short* src, short* lower_bound, short* upper_bound, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > upper_bound[0] && src[index] > (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (upper_bound[0] >= 0) {
                tmp[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else if (src[index] > upper_bound[0] && src[index] <= (upper_bound[0] + (upper_bound[0] - lower_bound[0]))) {
            //do a shift downwards by upperbound - lowerbound
            tmp[block_index] = src[index] - (upper_bound[0] - lower_bound[0]);
        }
        if (src[index] <= upper_bound[0] && src[index] >= lower_bound[0]) {
            tmp[block_index] = src[index];
            //do nothing
        } else if (src[index] < lower_bound[0] && src[index] >= (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do a shift upwards by upperbound - lowerbound
            tmp[block_index] = src[index] + (upper_bound[0] - lower_bound[0]);
        } else if (src[index] < lower_bound[0] && src[index] < (lower_bound[0] - (upper_bound[0] - lower_bound[0]))) {
            //do the normal mod thing
            if (lower_bound[0] >= 0) {
                tmp[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) + lower_bound[0];
            } else {
                tmp[block_index] = (src[index] % (upper_bound[0] - lower_bound[0])) - lower_bound[0];
            }
        } else {
            //printf("warning: unhandled short int limiting operation\n");
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__
void vector_sort_tensor_short(unsigned int* size, short* src, short* vectors, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp[block_index] = src[vectors[index]];
	    //printf("At index %d use vector %d to set to %d\n", index, vectors[index], src[vectors[index]]);
	} else {
	    tmp[block_index] = src[(vectors[index] % size[0])];
	}
    }
    __syncthreads();
    result[index] = tmp[block_index];

}

__global__
void vector_add_tensor_short(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[vectors[block_index]] = src[index] + other[vectors[index]];
	} else {
            tmp_result[vectors[block_index]] = src[index] + other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_sub_tensor_short(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[vectors[block_index]] = src[index] - other[vectors[index]];
	} else {
            tmp_result[vectors[block_index]] = src[index] - other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_mul_tensor_short(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[vectors[block_index]] = src[index] * other[vectors[index]];
	} else {
            tmp_result[vectors[block_index]] = src[index] * other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_div_tensor_short(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[vectors[block_index]] = src[index] / other[vectors[index]];
	} else {
            tmp_result[vectors[block_index]] = src[index] / other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_gate_tensor_short(unsigned int* size, short* src, short* booleans, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            if (booleans[index] >= 1) {
                tmp_result[vectors[block_index]] = src[vectors[index]];
            } else {
		tmp_result[vectors[block_index]] = 0;
	    }
	} else {
            if (booleans[block_index] >= 1) {
                tmp_result[vectors[block_index] % size[0]] = src[(vectors[index] % size[0])];
            } else {
		tmp_result[vectors[block_index] % size[0]] = 0;
	    }
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void set_tensor_short(unsigned int* size, short* src, unsigned int* index, short* value) {
    extern __shared__ short tmp_result[];
    unsigned int dindex = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("firing up a kernel...\n");
    if (dindex == index[0]) {
        tmp_result[0] = value[0];
        //printf("dindex is %d, index is %d, and value is %d.\n", dindex, index[0], value[0]);
    }
    __syncthreads();
    src[index[0]] = value[0];
    //printf("src value at the index %d is now %d\n", index[0], src[index[0]]);
}
 
__global__ void get_tensor_value_short(unsigned int* size, short* src, unsigned int* index, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int dindex = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (dindex == index[0]) {
        result[0] = src[index[0]];
    }
    //__syncthreads();
    //printf("Value gotten from within the kernel: %d\n", result[0]);
}

        
        
__global__ void zeros_tensor_short( unsigned int* size, short* data) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("Printing from within zeros tensor kernel! Index: %d\n", index);

    if (index < size[0]) {
        tmp[block_index] = 0;
        //printf("setting to %d\n", value);
    }

    __syncthreads();
    data[index] = tmp[block_index];
    //data[index] = tmp[0];
}

__global__
void ones_tensor_short( unsigned int* size, short* data) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    //printf("printing from within ones tensor kernel!\n");
    if (index < size[0]) {
        tmp[block_index] = 1;
        //printf("setting to %d\n", value);
    }
     __syncthreads();
    data[index] = tmp[block_index];
}

__global__
void print_tensor_short( unsigned int* size, short* data) {
    //extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    //unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        //tmp[block_index] = data[index];
        printf("index: %d, value: %d\n", index, data[index]);
    }
    __syncthreads();
}
    

__global__
void fill_tensor_short( unsigned int* size, short* data, short* value) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = value[0];
        //printf("setting to %d\n", value[0]);
    }
    __syncthreads();
    data[index] = tmp[block_index];
    //unsigned int stride = blockDim.x - 1;
    //printf("Thread index: %d\n", index);
    //printf("Stride: %d\n", stride);
    //for (unsigned int i = index; i < tensor->size[0]; i += stride) {
    //    tensordata_short[i] = value;
    //    printf("Setting to %d\n", value);
    //}
}

__global__
void negate_tensor_short( unsigned int* size, short* data1, short* data3) {
    extern __shared__ short tmp1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp1[block_index] = -data1[index];
    }
    __syncthreads();
    data3[index] = tmp1[block_index];
}

__global__
void add_tensor_short( unsigned int* size, short* data1, short* data2, short* data3) {
    extern __shared__ short tmp1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp1[block_index] = data1[index] + data2[index];
    }
    __syncthreads();
    data3[index] = tmp1[block_index];
}

__global__
void sub_tensor_short( unsigned int* size, short* data1, short* data2, short* data3) {
    extern __shared__ short tmp1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp1[block_index] = data1[index] - data2[index];
    }
    __syncthreads();
    data3[index] = tmp1[block_index];
}

__global__
void mul_tensor_short( unsigned int* size, short* data1, short* data2, short* data3) {
    extern __shared__ short tmp1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp1[block_index] = data1[index] * data2[index];
    }
    __syncthreads();
    data3[index] = tmp1[block_index];
}

__global__
void div_tensor_short( unsigned int* size, short* data1, short* data2, short* data3) {
    extern __shared__ short tmp1[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp1[block_index] = data1[index] / data2[index];
    }
    __syncthreads();
    data3[index] = tmp1[block_index];
}

__global__
void add_scalar_tensor_short(unsigned int* size, short* src, short* value,  short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmp_value[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    tmp_value[0] = value[0];
//printf("printing from thread %d\n", index);
//printf("source value: %d\n", src[index]);
//printf("scalar value: %d\n", value[0]);
//printf("temp value: %d\n", tmp_value[0]);
    if (index < size[0]) {
        tmp[block_index] = src[index] + tmp_value[0];
    }
//printf("temp output value: %d\n", tmp[block_index]);
    __syncthreads();
    result[index] = tmp[block_index];
//printf("actual output value: %d\n", result[index]);
}

__global__
void sub_scalar_tensor_short(unsigned int* size, short* src, short* value, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmpval;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmpval = value[0];
        tmp[block_index] = src[index] - tmpval;
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__
void mul_scalar_tensor_short(unsigned int* size, short* src, short* value, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmpval;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmpval = value[0];
        tmp[block_index] = src[index] * tmpval;
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__
void div_scalar_tensor_short(unsigned int* size, short* src, short* value, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmpval;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = src[index];
        tmpval = value[0];
        tmp[block_index] = src[index] / tmpval;
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__
void transpose_tensor_short(unsigned int* size, short* src, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        result[index] = src[size[0] - index - 1];
        //printf("transposing... index %d, result %d\n", index, result[index]);
        //printf("Printing from thread %d with value %d\n", index, result[index]);
    }
    __syncthreads();
    //result[index] = tmp[block_index];
}

__global__
void sum_tensor_short( unsigned int* size, short* src, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmp2[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = src[index];
        tmp2[block_index] = result[index];
        if (block_index % 2 == 0) {
            tmp2[(block_index / 2)] = tmp[block_index] + tmp[(block_index + 1)];
        }
    }
    __syncthreads();
    result[index] = tmp2[0];
}

__global__
void mean_tensor_short( unsigned int* size, short* src, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmpval;
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = src[index];
        tmpval += tmp[block_index];
    }
    __syncthreads();
    result[index] = tmpval / size[0];
}
/**
__global__
void max_tensor(unsigned int* size, short* src, short* result) {
    extern __shared__ short tmp[];
    extern __shared__ short tmpval = result[0];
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
void min_tensor(unsigned int* size, short* src, short* result) {
    extern __shared__ short tmp[];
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
void gradient_tensor_short(unsigned int* size, unsigned int* indices, short* src, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        tmp[block_index] = src[indices[index]] - src[index];
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

    //short* tmp = (short*)memory;
    //unsigned int* get_index = (unsigned int*)(memory + sizeof(short) * size[0]);
    //unsigned int tmp_index = 0;
    //unsigned int temp = 0;
    //unsigned int temp2 = 1;
    //extern __shared__ unsigned int get_index[];
    /*
    if (index < size[0]) {
        for (int i = dims[0]; i > 0; i--) {
            unsigned int count = 0;
            temp = 0;
            temp2 = 1;
            for (int j = i - 1; j > 0; j--) {
                temp2 *= domains[j];
                count++;
            }
            //temp *= temp2;
            while (temp <= index) {
                temp += temp2;
                count++;
            }
            //temp = temp / temp2;
            if (temp > index) {
                count--;
            }
            //count--;
            get_index[index * (i - 1)] = count;
        }

        get_index[index * get_dim[0]] += 1;
        */


__global__
void gate_tensor_short(unsigned int* size, short* src, short* bools, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (bools[index] == 0) {
            tmp[block_index] = 0;
        } else {
            tmp[block_index] = src[index];
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__ 
void lesser_tensor_short(unsigned int* size, short* src, short* other, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] < other[index]) {
            tmp[block_index] = 1;
        } else {
            tmp[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__ 
void greater_tensor_short(unsigned int* size, short* src, short* other, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] > other[index]) {
            tmp[block_index] = 1;
        } else {
            tmp[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}


__global__ 
void lesser_equals_tensor_short(unsigned int* size, short* src, short* other, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] <= other[index]) {
            tmp[block_index] = 1;
        } else {
            tmp[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__ 
void greater_equals_tensor_short(unsigned int* size, short* src, short* other, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] >= other[index]) {
            tmp[block_index] = 1;
        } else {
            tmp[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

__global__ 
void equals_tensor_short(unsigned int* size, short* src, short* other, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
        if (src[index] == other[index]) {
            tmp[block_index] = 1;
        } else {
            tmp[block_index] = 0;
        }
    }
    __syncthreads();
    result[index] = tmp[block_index];
}

bool check_size_short( Tensor* tensor,  Tensor* other) {
    if (tensor->size[0] != other->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_short) != sizeof(&other->data_short)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

/** extern "C" **/ bool check_size_3_short( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->size[0] != other->size[0] || tensor->size[0] != result->size[0]) {
        //printf("Error: size mismatch\n");
        return false;
    }
    if (sizeof(&tensor->data_short) != sizeof(&other->data_short) || sizeof(&tensor->data_short) != sizeof(&result->data_short)) {
        //printf("Error: size mismatch\n");
        return false;
    }
    return true;
}

int get_device_dim_short(unsigned int size) {
    return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

int get_device_dim_remainder_short(unsigned int size) {
    return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
}

__global__ void vector_resize_tensor_short(unsigned int* size_small, unsigned int* size_large, short* src, short* vectors, short* result) {
    extern __shared__ short tmp[];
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

__global__ void tensor_enlarge_short(unsigned int* size_small, unsigned int* size_large, unsigned int* scale_factor, short* src, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {
        result[index] = src[int(index/scale_factor[0])];
    }
}

__global__ void bilinear_interpolate_tensor_enlarge_short(unsigned int* size_small, unsigned int* dims_small, unsigned int* size_large, unsigned int* dims_large, double* scale_factor, double* sqrt2, short* src, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size_large[0]) {

    }
}





/**
extern "C" void vector_logical_and_tensor_short(Tensor_short* src, Tensor_short* other, Tensor_short* vectors, Tensor_short* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_and_tensor_short_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(src->dims, srcdata_short, otherdata_short, vectorsdata_short, resultdata_short);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_or_tensor_short(Tensor_short* src, Tensor_short* other, Tensor_short* vectors, Tensor_short* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_or_tensor_short_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(src->dims, srcdata_short, otherdata_short, vectorsdata_short, resultdata_short);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_xor_tensor_short(Tensor_short* src, Tensor_short* other, Tensor_short* vectors, Tensor_short* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_xor_tensor_short_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(src->dims, srcdata_short, otherdata_short, vectorsdata_short, resultdata_short);
    cudaDeviceSynchronize();
}

extern "C" void vector_logical_nor_tensor_short(Tensor_short* src, Tensor_short* other, Tensor_short* vectors, Tensor_short* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_logical_nor_tensor_short_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(src->dims, srcdata_short, otherdata_short, vectorsdata_short, resultdata_short);
    cudaDeviceSynchronize();
}

extern "C" void vector_gate_tensor_short(Tensor_short* src, Tensor_short* other, Tensor_short* vectors, Tensor_short* result) {
    unsigned int dim0;
    cudaMemcpy(dim0, src->dims[0], sizeof(unsigned int), cudamemcpyDeviceToHost);
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int) * (2 + dim0));
    cudaMemcpy(dims, src->dims[0],sizeof(unsigned int) * (2 + dim0) cudaMemcpyDeviceToHost);
    vector_gate_tensor_short_kernel<<<(dims[dime[0] + 1] + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(src->dims, srcdata_short, otherdata_short, vectorsdata_short, resultdata_short);
    cudaDeviceSynchronize();
}
**/
