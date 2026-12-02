#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include "defines.h"
//#include "rand.h"
//#ifdef __cplusplus
//extern "C" {
//    #include "tensor.h"
//}
//#else
#include "tensor.h"
#include "rand.h"
//#endif
#ifdef __DEBUG__
#endif

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM  65536

void set_cpu_to_device_tensor(Tensor* tensor);
void set_device_to_cpu_tensor(Tensor* tensor);
void get_tensor_size_wrapper(Tensor* tensor, unsigned int size);
void copy_device_to_device_tensor(Tensor* tensor, Tensor* result);
void copy_device_to_cpu_tensor(Tensor* tensor, Tensor* result);
void copy_cpu_to_device_tensor(Tensor* tensor, Tensor* result);
void copy_cpu_to_cpu_tensor(Tensor* tensor, Tensor* result);

//__global__ void randomize_tensor(unsigned int* size, short* src, short* result, short* lower_bound, short* upper_bound);
__global__ void vector_sort_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
__global__ void vector_add_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
__global__ void vector_sub_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
__global__ void vector_mul_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
__global__ void vector_div_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
__global__ void vector_gate_tensor(unsigned int* size, short* src, short* booleans, short* vectors, short* result);
__global__ void set_tensor(unsigned int* size, short* src, unsigned int* index, short* value);
__global__ void get_tensor_value(unsigned int* size, short* src, unsigned int* index, short* result);
__global__ void zeros_tensor( unsigned int* size, short* data );
__global__ void ones_tensor( unsigned int* size, short* data);
__global__ void print_tensor( unsigned int* size, short* data);
__global__ void fill_tensor( unsigned int* size, short* data, short* value);
__global__ void add_tensor( unsigned int* size, short* data1, short* data2, short* data3);
__global__ void sub_tensor( unsigned int* size, short* data1, short* data2, short* data3);
__global__ void mul_tensor( unsigned int* size, short* data1, short* data2, short* data3);
__global__ void div_tensor( unsigned int* size, short* data1, short* data2, short* data3);
__global__ void add_scalar_tensor(unsigned int* size, short* src, short* value, short* result);
__global__ void sub_scalar_tensor(unsigned int* size, short* src, short* value, short* result);
__global__ void mul_scalar_tensor(unsigned int* size, short* src, short* value, short* result);
__global__ void div_scalar_tensor(unsigned int* size, short* src, short* value, short* result);
__global__ void transpose_tensor(unsigned int* size, short* src, short* result);
__global__ void sum_tensor(unsigned int* size, short* src, short* result);
__global__ void mean_tensor(unsigned int* size, short* src, short* result);
//__global__ void max_tensor(unsigned int* size, short* src, short* result);
//__global__ void min_tensor(unsigned int* size, short* src, short* result);
__global__ void gradient_tensor(unsigned int* size, short* src, short* result);
__global__ void gate_tensor(unsigned int* size, short* src, short* bools, short* result);
bool check_if_cuda_tensor(Tensor* tensor);
__global__ void negate_tensor(Tensor* tensor, Tensor* result);
bool check_size( Tensor* tensor,  Tensor* other);
int get_device_dim(unsigned int size);
int get_device_dim_remainder(unsigned int size);
bool is_type_default(unsigned int* type);
bool is_type_short(unsigned int* type);
bool is_type_int(unsigned int* type);
bool is_type_float(unsigned int* type);
bool is_type_double(unsigned int* type);
bool is_type_long(unsigned int* type);

bool is_type_default(unsigned int* type) {
    if (type[0] == 0) {
	return true;
    } else {
	return false;
    }
}

bool is_type_short(unsigned int* type) {
    if (type[0] == 1) {
	return true;
    } else {
	return false;
    }
}

bool is_type_int(unsigned int* type) {
    if (type[0] == 2) {
	return true;
    } else {
	return false;
    }
}

bool is_type_float(unsigned int* type) {
    if (type[0] == 3) {
	return true;
    } else {
	return false;
    }
}

bool is_type_double(unsigned int* type) {
    if (type[0] == 4) {
	return true;
    } else {
	return false;
    }
}

bool is_type_long(unsigned int* type) {
    if (type[0] == 5) {
	return true;
    } else {
	return false;
    }
}

/** extern "C" **/ Tensor* create_tensor(unsigned int* dims, unsigned int* domains, unsigned int* type) {
    static Tensor tensor;
    tensor.dims = (unsigned int*) malloc(sizeof(unsigned int));
    tensor.dims[0] = dims[0];

    tensor.domains = (unsigned int*) malloc(sizeof(unsigned int));
    tensor.size = (unsigned int*) malloc(sizeof(unsigned int));
    tensor.size[0] = 1;
    for (int i = 0; i < dims[0]; i++) {
	tensor.domains[i] = domains[i];
        tensor.size[0] *= domains[i];
    }

    if (is_type_short(type)) {
        tensor.data_short = (short*) malloc(tensor.size[0]  * sizeof(short)); 
    } else if (is_type_int(type)) {
	tensor.data_int = (int*) malloc(tensor.size[0] * sizeof(int));
    } else if (is_type_float(type)) {
	tensor.data_float = (float*) malloc(tensor.size[0] * sizeof(float));
    } else if (is_type_double(type)) {
	tensor.data_double = (double*) malloc(tensor.size[0] * sizeof(double));
    } else if (is_type_long(type)) {
	tensor.data_long = (long*) malloc(tensor.size[0] * sizeof(long));
    } else if (is_type_default(type)) {
	tensor.data = (long*) malloc(tensor.size[0] * sizeof(long));
    }

    return &tensor;
}

/** extern "C" **/ void destroy_tensor(Tensor* tensor) {
    free(tensor->data);
    free(tensor->size);
    free(tensor->dims);
    free(tensor->domains);
    free(tensor->type);
    free(tensor);
    tensor = NULL;
}

void get_tensor_size_wrapper(Tensor* tensor, unsigned int* size) {
    cudaError_t err = cudaMemcpy(size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    //printf("Printing the size from get_tensor_size_wrapper() function: %d\n", size);
}

void set_cpu_to_device_tensor(Tensor* tensor) {
    Tensor* d_tensor = (Tensor*) malloc(sizeof(Tensor));
    cudaMalloc((void **) &d_tensor->size, sizeof(unsigned int));
    cudaMemcpy(d_tensor->size, tensor->size, sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMalloc((void **) &d_tensor->data, tensor->size[0] * sizeof(short));
    cudaMemcpy(d_tensor->data, tensor->data, tensor->size[0] * sizeof(short), cudaMemcpyHostToDevice);
    free(tensor->data);
    free(tensor->size);
    tensor = d_tensor;
    d_tensor = NULL;
    free(d_tensor);
}

void set_device_to_cpu_tensor(Tensor* tensor) {
    Tensor* c_tensor = (Tensor*) malloc(sizeof(Tensor*));
    c_tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(&c_tensor->size, &tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    c_tensor->data = (short*) malloc(sizeof(short) * c_tensor->size[0]);
    cudaMemcpy(&c_tensor->data, &tensor->data, sizeof(short) * c_tensor->size[0], cudaMemcpyDeviceToHost);
    cudaFree(tensor->size);
    cudaFree(tensor->data);
    tensor = c_tensor;
    c_tensor = NULL;
}

void copy_device_to_device_tensor(Tensor* tensor, Tensor* result) {
    cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToDevice);
    cudaMemcpy(result->data, tensor->data, sizeof(short) * tensor->size[0], cudaMemcpyDeviceToDevice);
}

void copy_device_to_cpu_tensor(Tensor* tensor, Tensor* result) {
    //printf("printing from line 1 of copy_device_to_cpu_tensor");
    cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("printing from line 2 of copy_device_to_cpu_tensor");
    cudaMemcpy(result->data, tensor->data, (sizeof(short) * result->size[0]), cudaMemcpyDeviceToHost);
    //printf("printing from line 3 of copy_device_to_cpu_tensor");
    cudaDeviceSynchronize();
    //printf("printing from line 4 of copy_device_to_cpu_tensor");
}

void copy_cpu_to_device_tensor(Tensor* tensor, Tensor* result) {
    cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(result->data, tensor->data, sizeof(short) * tensor->size[0], cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void copy_cpu_to_cpu_tensor(Tensor* tensor, Tensor* result) {
    memcpy(result->size, tensor->size, sizeof(unsigned int));
    memcpy(result->data, tensor->data, sizeof(short) * tensor->size[0]);
}

/** extern "C" **/ void copy_tensor(Tensor* tensor, Tensor* result) {
  result = tensor;
}

bool check_if_cuda_tensor(Tensor* tensor) {
  cudaPointerAttributes attributes;
  cudaPointerGetAttributes(&attributes, tensor->size);
  if (attributes.type == cudaMemoryTypeHost) {
    return false;
  } else if (attributes.type == cudaMemoryTypeDevice) {
    return true;
  } else {
    return false;
  }
}

/** extern "C" **/ Tensor* create_device_tensor(unsigned int* dims, unsigned int* domains, unsigned int* type) {
    //printf("step 1\n");
    Tensor *tensor = (Tensor*) malloc(sizeof(Tensor*));

    cudaError_t err = cudaMalloc((void **) &tensor->type, sizeof(unsigned int));
    err = cudaMemcpy(tensor->type, type, sizeof(unsigned int), cudaMemcpyHostToDevice);

    err = cudaMalloc((void **) &tensor->domains, (sizeof(unsigned int) * dims[0]));
    unsigned int temp = 1;
    for (int i = 0; i < dims[0]; i++) {
	temp *= domains[i];
	err = cudaMemcpy(&(tensor->domains[i]), &domains[i], sizeof(unsigned int), cudaMemcpyHostToDevice);
    }

    err = cudaMalloc((void **) &tensor->size, sizeof(unsigned int));
    err = cudaMemcpy(tensor->size, &temp, sizeof(unsigned int), cudaMemcpyHostToDevice);

    if (is_type_short(type)) {
        err = cudaMalloc((void **) &tensor->data_short, sizeof(short) * temp);
    } else if (is_type_int(type)) {
        err = cudaMalloc((void **) &tensor->data_int, sizeof(int) * temp);
    } else if (is_type_float(type)) {
        err = cudaMalloc((void **) &tensor->data_float, sizeof(float) * temp);
    } else if (is_type_double(type)) {
        err = cudaMalloc((void **) &tensor->data_double, sizeof(double) * temp);
    } else if (is_type_long(type)) {
        err = cudaMalloc((void **) &tensor->data_long, sizeof(long) * temp);
    } else if (is_type_default(type)) {
	err = cudaMalloc((void **) &tensor->data_int, sizeof(int) * temp);
    }

    err = cudaDeviceSynchronize();
    
    return tensor;
}

/** extern "C" **/ void clone_tensor(Tensor* tensor, Tensor* result) {
  bool is_cuda1 = check_if_cuda_tensor(tensor);
  bool is_cuda2 = check_if_cuda_tensor(result);
  if (is_cuda1 && is_cuda2) {
    copy_device_to_device_tensor(tensor, result);
  } else if (!is_cuda1 && !is_cuda2) {
    copy_cpu_to_cpu_tensor(tensor, result);
  } else if (is_cuda1 && !is_cuda2) {
    copy_device_to_cpu_tensor(tensor, result);
  } else if (!is_cuda1 && is_cuda2) {
    copy_cpu_to_device_tensor(tensor, result);
  }
}

/** extern "C" **/ void destroy_device_tensor(Tensor* tensor) {
    cudaFree(tensor->data);
    cudaFree(tensor->size);
    free(tensor);
    tensor = NULL;
}

void init_cpu_tensor(Tensor* tensor, unsigned int size) {

    tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->data = (short*)malloc(size * sizeof(short));
    tensor->size[0] = size;
}
/**
__global__
void randomize_tensor(unsigned int* size, short* src, short* lower_bound, short* upper_bound, short* result) {
    extern __shared__ short tmp[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	randomize_short(&src[index], lower_bound, upper_bound);
        tmp[block_index] = src[index];
    }
    __syncthreads();
    result[index] = tmp[block_index];
}
**/

__global__
void vector_sort_tensor(unsigned int* size, short* src, short* vectors, short* result) {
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
void vector_add_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[block_index] = src[index] + other[vectors[index]];
	} else {
            tmp_result[block_index] = src[index] + other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_sub_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[block_index] = src[index] - other[vectors[index]];
	} else {
            tmp_result[block_index] = src[index] - other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_mul_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[block_index] = src[index] * other[vectors[index]];
	} else {
            tmp_result[block_index] = src[index] * other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_div_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            tmp_result[block_index] = src[index] / other[vectors[index]];
	} else {
            tmp_result[block_index] = src[index] / other[(vectors[index] % size[0])];
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void vector_gate_tensor(unsigned int* size, short* src, short* booleans, short* vectors, short* result) {
    extern __shared__ short tmp_result[];
    unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_index = threadIdx.x;
    if (index < size[0]) {
	if (vectors[index] < size[0]) {
            if (booleans[index] >= 1) {
                tmp_result[block_index] = src[vectors[index]];
            } else {
		tmp_result[block_index] = 0;
	    }
	} else {
            if (booleans[block_index] >= 1) {
                tmp_result[block_index] = src[(vectors[index] % size[0])];
            } else {
		tmp_result[block_index] = 0;
	    }
	}
        __syncthreads();
        result[index] = tmp_result[block_index];
    }
}

__global__
void set_tensor(unsigned int* size, short* src, unsigned int* index, short* value) {
    if (index[0] < size[0]) {
        src[index[0]] = value[0];
    }
    __syncthreads();
}
 
__global__ void get_tensor_value(unsigned int* size, short* src, unsigned int* index, short* result) {
    if (index[0] < size[0]) {
        result[0] = src[index[0]];
    }
    __syncthreads;
    //printf("Value gotten from within the kernel: %d\n", result[0]);
}

        
        
        __global__ void zeros_tensor( unsigned int* size, short* data) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            //printf("Printing from within zeros tensor kernel! Index: %d\n", index);

            if (index < size[0]) {
                tmp[block_index] = 0;
                //printf("setting to %d\n", value);
            }

            __syncthreads();
            data[index] = tmp[0];
            //data[index] = tmp[0];
        }

        __global__
        void ones_tensor( unsigned int* size, short* data) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            //printf("printing from within ones tensor kernel!\n");
            if (index < size[0]) {
                tmp[block_index] = 1;
                //printf("setting to %d\n", value);
            }
             __syncthreads();
            data[index] = tmp[0];
        }

        __global__
        void print_tensor( unsigned int* size, short* data) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            if (index < size[0]) {
                tmp[block_index] = data[index];
                printf("index: %d, value: %d\n", index, tmp[block_index]);
            }
            __syncthreads();
        }
            

        __global__
        void fill_tensor( unsigned int* size, short* data, short* value) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            if (index < size[0]) {
                tmp[block_index] = value[0];
                //printf("setting to %d\n", value[0]);
            }
            __syncthreads();
            data[index] = tmp[0];
            //unsigned int stride = blockDim.x - 1;
            //printf("Thread index: %d\n", index);
            //printf("Stride: %d\n", stride);
            //for (unsigned int i = index; i < tensor->size[0]; i += stride) {
            //    tensor->data[i] = value;
            //    printf("Setting to %d\n", value);
            //}
        }

        __global__
        void add_tensor( unsigned int* size, short* data1, short* data2, short* data3) {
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
        void sub_tensor( unsigned int* size, short* data1, short* data2, short* data3) {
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
        void mul_tensor( unsigned int* size, short* data1, short* data2, short* data3) {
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
        void div_tensor( unsigned int* size, short* data1, short* data2, short* data3) {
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
        void add_scalar_tensor(unsigned int* size, short* src, short* value,  short* result) {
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
        void sub_scalar_tensor(unsigned int* size, short* src, short* value, short* result) {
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
        void mul_scalar_tensor(unsigned int* size, short* src, short* value, short* result) {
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
        void div_scalar_tensor(unsigned int* size, short* src, short* value, short* result) {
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
        void transpose_tensor(unsigned int* size, short* src, short* result) {
            extern __shared__ short tmp[];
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
        void sum_tensor( unsigned int* size, short* src, short* result) {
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
        void mean_tensor( unsigned int* size, short* src, short* result) {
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
        void gradient_tensor(unsigned int* size, short* src, short* result) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            if (index < size[0] - 1) {
                tmp[block_index] = src[index + 1] - src[index];
            }
	    else if (index == size[0] - 1) {
		tmp[block_index] = src[0] - src[index];
	    }
            __syncthreads();
            result[index] = tmp[block_index];
        }

        __global__
        void gate_tensor(unsigned int* size, short* src, short* bools, short* result) {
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
	void lesser_tensor(unsigned int* size, short* src, short* other, short* result) {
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
	void greater_tensor(unsigned int* size, short* src, short* other, short* result) {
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
	void lesser_equals_tensor(unsigned int* size, short* src, short* other, short* result) {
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
	void greater_equals_tensor(unsigned int* size, short* src, short* other, short* result) {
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
	void equals_tensor(unsigned int* size, short* src, short* other, short* result) {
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

       bool check_size( Tensor* tensor,  Tensor* other) {
            if (tensor->size[0] != other->size[0]) {
                //printf("Error: size mismatch\n");
                return false;
            }
            if (sizeof(&tensor->data) != sizeof(&other->data)) {
                //printf("Error: size mismatch\n");
                return false;
            }
            return true;
        }

        /** extern "C" **/ bool check_size_3( Tensor* tensor,  Tensor* other,  Tensor* result) {
            if (tensor->size[0] != other->size[0] || tensor->size[0] != result->size[0]) {
                //printf("Error: size mismatch\n");
                return false;
            }
            if (sizeof(&tensor->data) != sizeof(&other->data) || sizeof(&tensor->data) != sizeof(&result->data)) {
                //printf("Error: size mismatch\n");
                return false;
            }
            return true;
        }

        int get_device_dim(unsigned int size) {
            return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        }

        int get_device_dim_remainder(unsigned int size) {
            return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
        }

        __global__ void vector_resize_tensor(unsigned int* size_small, unsigned int* size_large, short* src, short* vectors, short* result) {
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

        __global__ void tensor_enlarge(unsigned int* size_small, unsigned int* size_large, unsigned int* scale_factor, short* src, short* result) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            if (index < size_large[0]) {
                result[index] = src[int(index/scale_factor[0])];
            }
        }

        __global__ void bilinear_interpolate_tensor_enlarge(unsigned int* size_small, unsigned int* dims_small, unsigned int* size_large, unsigned int* dims_large, double* scale_factor, double* sqrt2, short* src, short* result) {
            extern __shared__ short tmp[];
            unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
            unsigned int block_index = threadIdx.x;
            if (index < size_large[0]) {

            }
        }
        
__global__ void negate_tensor(unsigned int* size, short* data, short* result) {
  extern __shared__ short tmp[];
  unsigned int index = threadIdx.x + blockIdx.x * blockDim.x;
  unsigned int block_index = threadIdx.x;
  if (index < size[0]) {
    if (data[index] == 0) {
      tmp[block_index] = 1;
    } else {
      tmp[block_index] = 0;
    }
  }
  __syncthreads();
  result[index] = tmp[block_index];
}

void randomize_tensor_wrapper(Tensor* tensor, short* lower_bound, short* upper_bound, Tensor* result) {
    if (tensor->type[0] != result->type[0]) {
	//error handling
    }
    unsigned int* tmpsize = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(tmpsize, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    Tensor* temp = create_tensor(1, tmpsize[0], 1);
    copy_device_to_cpu_tensor(tensor, temp);
    
    for (int i = 0; i < (temp->size)[0]; i++) {
        temp->data[i] = randomize_short(lower_bound, upper_bound);
    }
    copy_cpu_to_device_tensor(temp, result);
    cudaDeviceSynchronize();
}

/** extern "C" **/ void negate_tensor_wrapper(Tensor* tensor, Tensor* result) {
    unsigned int* size = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size[0] < THREADS_PER_BLOCK) {
        negate_tensor<<<1, size[0], THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, result->data);
    } else if (size[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        negate_tensor<<<get_device_dim(size[0]), THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, result->data);
    } else {
        negate_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, result->data);
    }
    cudaDeviceSynchronize();
    free(size);
}

/** extern "C" **/ void vector_add_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int* size = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size[0] < THREADS_PER_BLOCK) {
        vector_add_tensor<<<1, size[0], 4*THREADS_PER_BLOCK*sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else if (size[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_add_tensor<<<get_device_dim(size[0]), THREADS_PER_BLOCK, 4*THREADS_PER_BLOCK*sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else {
        vector_add_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK, 4*THREADS_PER_BLOCK*sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
    free(size);
}

/** extern "C" **/ void vector_sub_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size < THREADS_PER_BLOCK) {
        vector_sub_tensor<<<1, size, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_sub_tensor<<<get_device_dim(size), THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else {
        vector_sub_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_mul_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size < THREADS_PER_BLOCK) {
        vector_mul_tensor<<<1, size, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_mul_tensor<<<get_device_dim(size), THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else {
        vector_mul_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_div_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size < THREADS_PER_BLOCK) {
        vector_div_tensor<<<1, size, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_div_tensor<<<get_device_dim(size), THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    } else {
        vector_div_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, other->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_gate_wrapper( Tensor* tensor,  Tensor* booleans,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size < THREADS_PER_BLOCK) {
        vector_gate_tensor<<<1, size, 4 * THREADS_PER_BLOCK * sizeof(short)>>>(tensor->size, tensor->data, booleans->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_gate_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, booleans->data, vectors->data, result->data);
    } else {
        vector_gate_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, booleans->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void zeros_tensor_wrapper( Tensor* tensor) {
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("%d\n", size);
    if (size < THREADS_PER_BLOCK) {
        zeros_tensor<<<1, size>>>(tensor->size, tensor->data);
        //printf("Ran the zeros tensor kernel!\n");
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        zeros_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data);
    } else {
        zeros_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data);
    }
    err = cudaDeviceSynchronize();
    //printf("Error: %s\n", cudaGetErrorString(err));
}

/** extern "C" **/ void ones_tensor_wrapper( Tensor* tensor) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Size: %d\n", size);
    if (size < THREADS_PER_BLOCK) {
        ones_tensor<<<1, size>>>(tensor->size, tensor->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        ones_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data);
    } else {
        ones_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_sort_tensor_wrapper( Tensor* tensor,  Tensor* vectors,  Tensor* result)  {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size < THREADS_PER_BLOCK) {
        vector_sort_tensor<<<1, size>>>(tensor->size, tensor->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_sort_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, vectors->data, result->data);
    } else {
        vector_sort_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, vectors->data, result->data);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void print_tensor_wrapper( Tensor* tensor) {
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Tensor size: %d\n", size);
    if (size == 4) {
        print_tensor<<<1, 4>>>(tensor->size, tensor->data);
    }
    err = cudaDeviceSynchronize();
    //printf("Error: %s\n", cudaGetErrorString(err));
    short val = -1;
    err = cudaMemcpy(&val, &tensor->data[0], sizeof(short), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Value at index 0: %d\n", val);
}

/** extern "C" **/ void fill_tensor_wrapper( Tensor* tensor, short* value) {
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Size: %d\n", size);
    short* device_value;
    cudaMalloc((void**) &device_value, sizeof(short));
    cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
    cudaError_t err = cudaDeviceSynchronize();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Size: %d\n", size);
    //printf("Value: %d\n", value);
    if (size < THREADS_PER_BLOCK) {
        fill_tensor<<<1, size>>>(tensor->size, tensor->data, device_value);
        //printf("Size is less than THREADS_PER_BLOCK.\n");
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        fill_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_value);
    } else {
        fill_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_value);
    }
    err = cudaDeviceSynchronize();
    //printf("Error: %s\n", cudaGetErrorString(err));
}

/** extern "C" **/ void set_tensor_wrapper( Tensor* tensor, unsigned int* index, short* value) {
    //printf("Retrieving size...");
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Setting device index...");
    unsigned int* device_index;
    cudaMalloc((void**) &device_index, sizeof(unsigned int));
    cudaMemcpy(device_index, index, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //printf("Setting device value...");
    short* device_value;
    cudaMalloc((void**) &device_value, sizeof(short));
    cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
    
    //printf("Calling device function...");
    if (index[0] < size) {
      set_tensor<<<1, 1>>>(tensor->size, tensor->data, device_index, device_value);
    }

    //printf("Calling cuda synchronize...");
    cudaDeviceSynchronize();
    //printf("Freeing unused device memory...");
    //printf("Before freeing, set value is: %d\n", value[0]);
    cudaFree(device_index);
    cudaFree(device_value);
    //printf("After freeing, set value is: %d\n", value[0]);
}

/** extern "C" **/ void get_tensor_value_wrapper( Tensor* tensor, unsigned int* index, short* value) {


    cudaError_t err = cudaGetLastError();
    //printf("Get_tensor_value_wrapper function...\n");
    //printf("Getting size...\n");
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Setting device index...\n");
    unsigned int* device_index = NULL;
    cudaMalloc((void**) &device_index, sizeof(unsigned int));
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    cudaMemcpy(device_index, index, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Setting device_value...\n");
    short* device_value = NULL;
    cudaMalloc((void**) &device_value, sizeof(short));
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    if (index[0] < size) {

        get_tensor_value<<<1, 1>>>(tensor->size, tensor->data, device_index, device_value);
    }
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    cudaDeviceSynchronize();
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Setting host value...\n");
    //short host_value = 0;
    cudaMemcpy(value, device_value, sizeof(short), cudaMemcpyDeviceToHost);
    //printf("Got value at index %d: %d\n", index[0], value[0]);
    err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Freeing pointers...\n");
    cudaFree(device_value);
    cudaFree(device_index);
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Returning value: %d\n", host_value);
    //value[0] = host_value;
    //err = cudaGetLastError();
    //printf("Error: %s\n", cudaGetErrorString(err));
}

/** extern "C" **/ void add_tensor_wrapper( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }

    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		add_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else {
		add_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		add_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else {
		add_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		add_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else {
		add_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		add_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else {
		add_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		add_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else {
		add_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void sub_tensor_wrapper( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		sub_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		sub_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else {
		sub_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		sub_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		sub_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else {
		sub_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		sub_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		sub_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else {
		sub_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		sub_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		sub_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else {
		sub_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		sub_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		sub_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else {
		sub_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void mul_tensor_wrapper( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		mul_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		mul_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else {
		mul_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		mul_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		mul_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else {
		mul_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		mul_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		mul_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else {
		mul_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		mul_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		mul_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else {
		mul_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		mul_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		mul_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else {
		mul_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}
/** extern "C" **/ void div_tensor_wrapper( Tensor* tensor,  Tensor* other,  Tensor* result) {

    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }
    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		div_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		div_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    } else {
		div_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		div_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		div_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    } else {
		div_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		div_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		div_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    } else {
		div_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		div_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		div_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    } else {
		div_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		div_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		div_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    } else {
		div_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}
/** extern "C" **/ void add_scalar_tensor_wrapper(Tensor* tensor, short* value, Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    add_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    add_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    add_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    add_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		add_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    } else {
		add_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void sub_scalar_tensor_wrapper(Tensor* tensor, short* value, Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    sub_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    sub_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    sub_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    sub_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    sub_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void mul_scalar_tensor_wrapper(Tensor* tensor, short* value, Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    mul_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    mul_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    mul_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    mul_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    mul_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void div_scalar_tensor_wrapper(Tensor* tensor, short* scalar, Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    unsigned int size = 0;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    div_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    div_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    div_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    div_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    div_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void transpose_tensor_wrapper(Tensor* tensor, Tensor* result) {
    if (tensor->type[0] != other->type[0] || tensor->type[0] != result->typep[0]) {
	//throw an error and quit
    }
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    transpose_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	} else {
	    transpose_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    transpose_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, result->data_int);
	} else {
	    transpose_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    transpose_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, result->data_float);
	} else {
	    transpose_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    transpose_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, result->data_double);
	} else {
	    transpose_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    transpose_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, result->data_long);
	} else {
	    transpose_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}


/** extern "C" **/ void sum_tensor_wrapper(Tensor* tensor, short* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    result[0] = 0;
    short* device_result = NULL;
    cudaMalloc((void**) &device_result, sizeof(short));
    cudaMemcpy(device_result, result, sizeof(short), cudaMemcpyHostToDevice);
    if (size / THREADS_PER_BLOCK == 0) {
        sum_tensor<<<1, size>>>(tensor->size, tensor->data, device_result);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        sum_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_result);
    } else {
        sum_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_result);
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void mean_tensor_wrapper(Tensor* tensor, short* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    result[0] = 0;
    short* device_result = NULL;
    cudaMalloc((void**) &device_result, sizeof(short));
    cudaMemcpy(device_result, result, sizeof(short), cudaMemcpyHostToDevice);
    if (size / THREADS_PER_BLOCK == 0) {
        mean_tensor<<<1, size>>>(tensor->size, tensor->data, device_result);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        mean_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_result);
    } else {
        mean_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, device_result);
    }
    cudaDeviceSynchronize();
}


/** extern "C"  void max_tensor_wrapper(Tensor* tensor, short* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        max_tensor<<<1, size>>>(tensor->size, tensor->data, result);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        max_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result);
    } else {
        max_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result);
    }
}

 extern "C"  void min_tensor_wrapper(Tensor* tensor, short* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        min_tensor<<<1, size>>>(tensor->size, tensor->data, result);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        min_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result);
    } else {
        min_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result);
    }
}
**/

/** extern "C" **/ void gradient_tensor_wrapper(Tensor* tensor, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        gradient_tensor<<<1, size>>>(tensor->size, tensor->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        gradient_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result->data);
    } else {
        gradient_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, result->data);
    }
}

/** extern "C" **/ void gate_tensor_wrapper(Tensor* tensor, Tensor* booleans, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        gate_tensor<<<1, size>>>(tensor->size, tensor->data, booleans->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        gate_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, booleans->data, result->data);
    } else {
        gate_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, booleans->data, result->data);
    }
}

/** extern "C" **/ void vector_resize_tensor_wrapper(Tensor* tensor, Tensor* vectors, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        vector_resize_tensor<<<1, size>>>(tensor->size, result->size, tensor->data, vectors->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        vector_resize_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data, vectors->data, result->data);
    } else {
        vector_resize_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data, vectors->data, result->data);
    }
}

/** extern "C" **/ void tensor_enlarge_wrapper(Tensor* tensor, unsigned int* scale_factor, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int* device_scale = NULL;
    cudaMalloc((void**) &device_scale, sizeof(unsigned int));
    cudaMemcpy(device_scale, scale_factor, sizeof(unsigned int), cudaMemcpyHostToDevice);
    if (size / THREADS_PER_BLOCK == 0) {
        tensor_enlarge<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        tensor_enlarge<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data, result->data);
    } else {
        tensor_enlarge<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data, result->data);
    }
}

/** extern "C" **/ void lesser_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        lesser_tensor<<<1, size>>>(tensor->size, tensor->data, other->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        lesser_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    } else {
        lesser_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    }
}

/** extern "C" **/ void greater_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        greater_tensor<<<1, size>>>(tensor->size, tensor->data, other->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        greater_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    } else {
        greater_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    }
}

/** extern "C" **/ void lesser_equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        lesser_equals_tensor<<<1, size>>>(tensor->size, tensor->data, other->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        lesser_equals_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    } else {
        lesser_equals_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    }
}

/** extern "C" **/ void greater_equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        greater_equals_tensor<<<1, size>>>(tensor->size, tensor->data, other->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        greater_equals_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    } else {
        greater_equals_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    }
}

/** extern "C" **/ void equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    unsigned int size;
    cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (size / THREADS_PER_BLOCK == 0) {
        equals_tensor<<<1, size>>>(tensor->size, tensor->data, other->data, result->data);
    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
        equals_tensor<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    } else {
        equals_tensor<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data, other->data, result->data);
    }
}
