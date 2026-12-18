#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
//#include "rand.h"
//#ifdef __cplusplus
//extern "C" {
//    #include "tensor.h"
//}
//#else
#include "defines.h"
#include "tensor.h"
#include "tensor_short.h"
#include "tensor_int.h"
#include "tensor_float.h"
#include "tensor_double.h"
#include "tensor_long.h"
#include "rand.h"
#include "io.h"
#include "img.h"
//#endif
#ifdef __DEBUG__
#endif

#define THREADS_PER_BLOCK 256
#define BLOCKS_MAXIMUM  65536

Tensor* set_cpu_to_device_tensor(Tensor* tensor);
Tensor* set_device_to_cpu_tensor(Tensor* tensor);
void get_tensor_size_wrapper(Tensor* tensor, unsigned int size);
void copy_device_to_device_tensor(Tensor* tensor, Tensor* result);
void copy_device_to_cpu_tensor(Tensor* tensor, Tensor* result);
void copy_cpu_to_device_tensor(Tensor* tensor, Tensor* result);
void copy_cpu_to_cpu_tensor(Tensor* tensor, Tensor* result);
/**
//__global__ void randomize_tensor(unsigned int* size, short* src, short* result, short* lower_bound, short* upper_bound);
//__global__ void vector_sort_tensor(unsigned int* size, short* src, short* other, short* vectors, short* result);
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
//__global__ void sum_tensor(unsigned int* size, short* src, short* result);
//__global__ void mean_tensor(unsigned int* size, short* src, short* result);
//__global__ void max_tensor(unsigned int* size, short* src, short* result);
//__global__ void min_tensor(unsigned int* size, short* src, short* result);
__global__ void gradient_tensor(unsigned int* size, short* src, short* result);
__global__ void gate_tensor(unsigned int* size, short* src, short* bools, short* result);
__global__ void negate_tensor(Tensor* tensor, Tensor* result);
**/
bool check_if_cuda_tensor(Tensor* tensor);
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

int get_device_dim(unsigned int size) {
    return ((size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

int get_device_dim_remainder(unsigned int size) {
    return (size - THREADS_PER_BLOCK*(size/THREADS_PER_BLOCK));
}


/** extern "C" **/ Tensor* create_tensor(unsigned int* dims, unsigned int* domains, unsigned int* type) {
    Tensor* tensor = (Tensor*) malloc(sizeof(Tensor));
    tensor->dims = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->dims[0] = dims[0];

    tensor->type = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->type[0] = type[0];

    tensor->domains = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->size[0] = 1;
    for (int i = 0; i < dims[0]; i++) {
	tensor->domains[i] = domains[i];
        tensor->size[0] *= domains[i];
    }

    if (is_type_short(type)) {
        tensor->data_short = (short*) malloc(tensor->size[0]  * sizeof(short)); 
    } else if (is_type_int(type)) {
	tensor->data_int = (int*) malloc(tensor->size[0] * sizeof(int));
    } else if (is_type_float(type)) {
	tensor->data_float = (float*) malloc(tensor->size[0] * sizeof(float));
    } else if (is_type_double(type)) {
	tensor->data_double = (double*) malloc(tensor->size[0] * sizeof(double));
    } else if (is_type_long(type)) {
	tensor->data_long = (long*) malloc(tensor->size[0] * sizeof(long));
    } else if (is_type_default(type)) {
	tensor->data_int = (int*) malloc(tensor->size[0] * sizeof(int));
    }

    return tensor;
}

/** extern "C" **/ void destroy_tensor(Tensor* tensor) {
    if (check_if_cuda_tensor(tensor)) {
	//error out
    }
    free(tensor->data_short);
    free(tensor->data_int);
    free(tensor->data_float);
    free(tensor->data_double);
    free(tensor->data_long);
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

Tensor* set_cpu_to_device_tensor(Tensor* tensor) {
    //printf("checking whats wrong with set cpu to device func\n");
    if (check_if_cuda_tensor(tensor)) {
	//error out
    }
    Tensor* d_tensor = create_device_tensor(tensor->dims, tensor->domains, tensor->type);
    //printf("part 1\n");
    //cudaMalloc((void **) &d_tensor->size, sizeof(unsigned int));
    //printf("part 2\n");
    //cudaMemcpy(d_tensor->size, tensor->size, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //printf("part 3\n");

    if (tensor->type[0] == 1) {
	//cudaMalloc((void **) &d_tensor->data_short, tensor->size[0] * sizeof(short));
	cudaMemcpy(d_tensor->data_short, tensor->data_short, tensor->size[0] * sizeof(short), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(tensor->data_short);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	//cudaMalloc((void **) &d_tensor->data_int, tensor->size[0] * sizeof(int));
	cudaMemcpy(d_tensor->data_int, tensor->data_int, tensor->size[0] * sizeof(int), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(tensor->data_int);
    } else if (tensor->type[0] == 3) {
	//cudaMalloc((void **) &d_tensor->data_float, tensor->size[0] * sizeof(float));
	cudaMemcpy(d_tensor->data_float, tensor->data_float, tensor->size[0] * sizeof(float), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(tensor->data_float);
    } else if (tensor->type[0] == 4) {
	//cudaMalloc((void **) &d_tensor->data_double, tensor->size[0] * sizeof(double));
	cudaMemcpy(d_tensor->data_double, tensor->data_double, tensor->size[0] * sizeof(double), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(tensor->data_double);
    } else if (tensor->type[0] == 5) {
	//cudaMalloc((void **) &d_tensor->data_long, tensor->size[0] * sizeof(long));
	cudaMemcpy(d_tensor->data_long, tensor->data_long, tensor->size[0] * sizeof(long), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(tensor->data_long);
    } else {
	//error out
    }
    //d_tensor->dims[0] = tensor->dims[0];
    //for (int i = 0; i < d_tensor->dims[0]; i++) {
	//d_tensor->domains[i] = tensor->domains[i];
    //}
    //printf("part 4\n");
    free(tensor->size);
    free(tensor->dims);
    free(tensor->domains);
    free(tensor->type);
    free(tensor);
    //printf("part 5\n");
    //printf("part 6\n");
    //printf("new tensor dims are %u\n", tensor->dims[0]);

    return d_tensor;
}

Tensor* set_device_to_cpu_tensor(Tensor* tensor) {
    if (!check_if_cuda_tensor(tensor)) {
	//error out
    }
    Tensor* c_tensor = (Tensor*) malloc(sizeof(Tensor*));
    c_tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(&c_tensor->size, &tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    c_tensor->type = (unsigned int*) malloc(sizeof(unsigned int));
    c_tensor->type[0] = tensor->type[0];
    c_tensor->dims = (unsigned int*) malloc(sizeof(unsigned int));
    c_tensor->dims[0] = tensor->dims[0];
    c_tensor->domains = (unsigned int*) malloc(c_tensor->dims[0] * sizeof(unsigned int));
    for (int i = 0; i < c_tensor->dims[0]; i++) {
	c_tensor->domains[i] = tensor->domains[i];
    }

    if (tensor->type[0] == 1) {
	c_tensor->data_short = (short*) malloc(sizeof(short) * c_tensor->size[0]);
	cudaMemcpy(&c_tensor->data_short, &tensor->data_short, sizeof(short) * c_tensor->size[0], cudaMemcpyDeviceToHost);
	cudaFree(tensor->data_short);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	c_tensor->data_int = (int*) malloc(sizeof(int) * c_tensor->size[0]);
	cudaMemcpy(&c_tensor->data_int, &tensor->data_int, sizeof(int) * c_tensor->size[0], cudaMemcpyDeviceToHost);
	cudaFree(tensor->data_int);
    } else if (tensor->type[0] == 3) {
	c_tensor->data_float = (float*) malloc(sizeof(float) * c_tensor->size[0]);
	cudaMemcpy(&c_tensor->data_float, &tensor->data_float, sizeof(float) * c_tensor->size[0], cudaMemcpyDeviceToHost);
	cudaFree(tensor->data_float);
    } else if (tensor->type[0] == 4) {
	c_tensor->data_double = (double*) malloc(sizeof(double) * c_tensor->size[0]);
	cudaMemcpy(&c_tensor->data_double, &tensor->data_double, sizeof(double) * c_tensor->size[0], cudaMemcpyDeviceToHost);
	cudaFree(tensor->data_double);
    } else if (tensor->type[0] == 5) {
	c_tensor->data_long = (long*) malloc(sizeof(long) * c_tensor->size[0]);
	cudaMemcpy(&c_tensor->data_long, &tensor->data_long, sizeof(long) * c_tensor->size[0], cudaMemcpyDeviceToHost);
	cudaFree(tensor->data_long);
    } else {
	//error out
    }
    cudaFree(tensor->size);
    free(tensor->type);
    free(tensor->dims);
    free(tensor->domains);
    tensor = c_tensor;
    c_tensor = NULL;
    return tensor;
}

void copy_device_to_device_tensor(Tensor* tensor, Tensor* result) {


    result->dims[0] = tensor->dims[0];
    result->domains[0] = tensor->domains[0];
    result->type[0] = tensor->type[0];
    cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToDevice);
    if (tensor->type[0] == 1) {
	cudaMemcpy(result->data_short, tensor->data_short, (sizeof(short) * result->size[0]), cudaMemcpyDeviceToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	cudaMemcpy(result->data_int, tensor->data_int, (sizeof(int) * result->size[0]), cudaMemcpyDeviceToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 3) {
	cudaMemcpy(result->data_float, tensor->data_float, (sizeof(float) * result->size[0]), cudaMemcpyDeviceToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 4) {
	cudaMemcpy(result->data_double, tensor->data_double, (sizeof(double) * result->size[0]), cudaMemcpyDeviceToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 5) {
	cudaMemcpy(result->data_long, tensor->data_long, (sizeof(long) * result->size[0]), cudaMemcpyDeviceToDevice);
	cudaDeviceSynchronize();
    }
}

void copy_device_to_cpu_tensor(Tensor* tensor, Tensor* result) {
    //printf("copy device to cpu tensor pt 1\n");
    result->dims[0] = tensor->dims[0];
    //printf("pt 2\n");
    result->domains[0] = tensor->domains[0];
    //printf("pt 3\n");
    result->type[0] = tensor->type[0];
    //printf("pt 4\n");
    //printf("results size is %d\n", result->size[0]);
    cudaError err = cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    if (tensor->type[0] == 1) {
	err = cudaMemcpy(result->data_short, tensor->data_short, (sizeof(short) * result->size[0]), cudaMemcpyDeviceToHost);
	//printf("Error: %s\n", cudaGetErrorString(err));
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	cudaMemcpy(result->data_int, tensor->data_int, (sizeof(int) * result->size[0]), cudaMemcpyDeviceToHost);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 3) {
	cudaMemcpy(result->data_float, tensor->data_float, (sizeof(float) * result->size[0]), cudaMemcpyDeviceToHost);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 4) {
	cudaMemcpy(result->data_double, tensor->data_double, (sizeof(double) * result->size[0]), cudaMemcpyDeviceToHost);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 5) {
	cudaMemcpy(result->data_long, tensor->data_long, (sizeof(long) * result->size[0]), cudaMemcpyDeviceToHost);
	cudaDeviceSynchronize();
    }
}

void copy_cpu_to_device_tensor(Tensor* tensor, Tensor* result) {
    result->dims[0] = tensor->dims[0];
    result->domains[0] = tensor->domains[0];
    result->type[0] = tensor->type[0];
    cudaError err = cudaMemcpy(result->size, tensor->size, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //printf("Error 1 maybe: %s\n", cudaGetErrorString(err));
    if (tensor->type[0] == 1) {
	err = cudaMemcpy(result->data_short, tensor->data_short, (sizeof(short) * tensor->size[0]), cudaMemcpyHostToDevice);
	//printf("Error 1 maybe: %s\n", cudaGetErrorString(err));
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	cudaMemcpy(result->data_int, tensor->data_int, (sizeof(int) * tensor->size[0]), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 3) {
	cudaMemcpy(result->data_float, tensor->data_float, (sizeof(float) * tensor->size[0]), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 4) {
	cudaMemcpy(result->data_double, tensor->data_double, (sizeof(double) * tensor->size[0]), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
    } else if (tensor->type[0] == 5) {
	cudaMemcpy(result->data_long, tensor->data_long, (sizeof(long) * tensor->size[0]), cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
    }
}

void copy_cpu_to_cpu_tensor(Tensor* tensor, Tensor* result) {
    result[0] = tensor[0];
}

/** extern "C" **/ void copy_tensor(Tensor* tensor, Tensor* result) {
  result[0] = tensor[0];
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
    Tensor *tensor = (Tensor*) malloc(sizeof(Tensor));
    //printf("step 2\n");
    tensor->type = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->type[0] = type[0];
    tensor->dims = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->dims[0] = dims[0];
    tensor->domains = (unsigned int*) malloc(sizeof(unsigned int) * dims[0]);
    //printf("step 3\n");
    /*
    cudaError_t err = cudaMalloc((void **) &tensor->type, sizeof(unsigned int));
    err = cudaMemcpy(tensor->type, type, sizeof(unsigned int), cudaMemcpyHostToDevice);

    err = cudaMalloc((void **) &tensor->domains, (sizeof(unsigned int) * dims[0]));
    */
    unsigned int temp = 1;
    for (int i = 0; i < dims[0]; i++) {
	//printf("printing in the dims loop #%d\n", i);
	tensor->domains[i] = domains[i];
	//printf("made it past setting domains...\n");
	temp *= domains[i];
	//err = cudaMemcpy(&(tensor->domains[i]), &domains[i], sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
    //printf("step 4\n");

    cudaError_t err = cudaMalloc((void **) &tensor->size, sizeof(unsigned int));
    err = cudaMemcpy(tensor->size, &temp, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("step 5\n");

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
    //printf("step 6\n");

    err = cudaDeviceSynchronize();
    
    //printf("step 7\n");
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
    if (!check_if_cuda_tensor(tensor)) {
	//error out
    }
    cudaFree(tensor->data_short);
    cudaFree(tensor->data_int);
    cudaFree(tensor->data_float);
    cudaFree(tensor->data_double);
    cudaFree(tensor->data_long);
    cudaFree(tensor->size);
    free(tensor->type);
    free(tensor->dims);
    free(tensor->domains);
    free(tensor);
    tensor = NULL;
}

unsigned int* get_vector_from_index(unsigned int* dims, unsigned int* domains, unsigned int* index) {
    unsigned int* vector = (unsigned int*) malloc(sizeof(unsigned int) * dims[0]);
    //printf("inside it is...%u\n", index[0]);
    int leftover = index[0];
    for (int i = dims[0] - 1; i >= 0; i--) {
	unsigned int count = 0;
	unsigned int temp = 0;
	unsigned int temp2 = 1;
	for (int j = i - 1; j >= 0; j--) {
	    temp2 *= domains[j];
	    count++;
	}
	while (temp <= leftover) {
	    temp += temp2;
	    count++;
	}
	if (temp > leftover) {
	    temp -= temp2;
	    count--;
	}
	leftover -= temp;
	//printf("the leftovers are %i\n", leftover);
	//printf("and the count is at %u\n", count);
	vector[i] = count;
    }
    return vector;
}

unsigned int* get_index_from_vector(unsigned int* dims, unsigned int* domains, unsigned int* vector) {
    unsigned int* index = (unsigned int*) malloc(sizeof(unsigned int));
    index[0] = 0;
    //printf("dims is %u\n", dims[0]);
    //printf("domains is %u\n", domains[0]);
    //printf("vector is %u\n", vector[0]);
    for (int i = 0; i < dims[0]; i++) {
	unsigned int temp = vector[dims[0] - i - 1];
	//printf("temp at first is: %u\n", temp);
	for (int j = (i + 1); j < dims[0]; j++) {
	    temp *= domains[dims[0] - j - 1];
	    //printf("temp is currently at: %u\n", temp);
	}
	//printf("temp ends up as...%u\n", temp);
	index[0] += temp;
	//printf("and index right now is... %u\n", index[0]);
    }
    //printf("index ends up as...%u\n", index[0]);
    return index;
}


void save_tensor_wrapper(Tensor* tensor, char* filepath, unsigned int len) {
    Tensor* temptensor = create_tensor(tensor->dims, tensor->domains, tensor->type);
    copy_device_to_cpu_tensor(tensor, temptensor);
    if (tensor->type[0] == 1) {
	save_tensor_to_tpss_short(temptensor->dims, temptensor->domains, temptensor->size, temptensor->data_short, filepath, len);
	free(temptensor->data_short);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	save_tensor_to_tpss_int(temptensor->dims, temptensor->domains, temptensor->size, temptensor->data_int, filepath);
	free(temptensor->data_int);
    } else if (tensor->type[0] == 3) {
	save_tensor_to_tpss_float(temptensor->dims, temptensor->domains, temptensor->size, temptensor->data_float, filepath);
	free(temptensor->data_float);
    } else if (tensor->type[0] == 4) {
	save_tensor_to_tpss_double(temptensor->dims, temptensor->domains, temptensor->size, temptensor->data_double, filepath);
	free(temptensor->data_double);
    } else if (tensor->type[0] == 5) {
	save_tensor_to_tpss_long(temptensor->dims, temptensor->domains, temptensor->size, temptensor->data_long, filepath);
	free(temptensor->data_long);
    } else {
	//error
    }
    free(temptensor->dims);
    free(temptensor->domains);
    free(temptensor->size);
    free(temptensor);
}

Tensor* load_tensor_wrapper(char* filepath, unsigned int len) {
    Tensor* temptensor = read_tensor_from_tpss(filepath, len);
    Tensor* tensor = create_device_tensor(temptensor->dims, temptensor->domains, temptensor->type);
    copy_cpu_to_device_tensor(temptensor, tensor);
    free(temptensor);
    return tensor;
}

Tensor* load_image_tensor_wrapper(unsigned int len, unsigned int width, unsigned int height, unsigned int type, char* bytes) {
    unsigned int* dims = (unsigned int*) malloc(sizeof(unsigned int));
    dims[0] = 2;
    unsigned int* domains = (unsigned int*) malloc(sizeof(unsigned int) * dims[0]);
    domains[0] = width;
    domains[1] = height;
    unsigned int* t_type = (unsigned int*) malloc(sizeof(unsigned int));
    t_type[0] = type;
    Tensor* tensor = create_tensor(dims, domains, t_type);

    if (type == 1) {
	for (int i = 0; i < len; i++) {
	    memcpy(&bytes[i], &tensor->data_short[i], sizeof(char));
	}
    } else if (type == 2 || type == 0) {
	for (int i = 0; i < len; i++) {
	    memcpy(&bytes[i], &tensor->data_int[i], sizeof(char));
	}
    } else if (type == 3) {
	for (int i = 0; i < len; i++) {
	    memcpy(&bytes[i], &tensor->data_float[i], sizeof(char));
	}
    } else if (type == 4) {
	for (int i = 0; i < len; i++) {
	    memcpy(&bytes[i], &tensor->data_double[i], sizeof(char));
	}
    } else if (type == 5) {
	for (int i = 0; i < len; i++) {
	    memcpy(&bytes[i], &tensor->data_long[i], sizeof(char));
	}
    } else {
	//error handling
    }
    //printf("going into set_cpu dims are...%u\n", tensor->dims[0]);
    tensor = set_cpu_to_device_tensor(tensor);
    //printf("after it, set_cpu dims are...%u\n", tensor->dims[0]);
    free(dims);
    free(domains);
    free(t_type);

    return tensor;
}

bool check_tensor_size_equals(Tensor* tensor, Tensor* other) {
    if (tensor->dims[0] == other->dims[0]) {
	unsigned int size1 =  1;
	unsigned int size2 =  1;
	for (int i = 0; i < tensor->dims[0]; i++) {
	    size1 *= tensor->domains[i];
	    size2 *= other->domains[i];
	}
	if (size1 == size2) {
	    return true;
	}
    } else {
	return false;
    }
    return false;
}

bool check_tensor_size_greater_equals(Tensor* tensor, Tensor* other) {
    if (tensor->dims[0] == other->dims[0]) {
	unsigned int size1 =  1;
	unsigned int size2 =  1;
	for (int i = 0; i < tensor->dims[0]; i++) {
	    size1 *= tensor->domains[i];
	    size2 *= other->domains[i];
	}
	if (size1 >= size2) {
	    return true;
	}
    } else {
	return false;
    }
    return false;
}

bool check_tensor_dims(Tensor* tensor, Tensor* other) {
    if (tensor->dims[0] == other->dims[0]) {
	bool check = true;
	for (int i = 0; i < tensor->dims[0]; i++) {
	    if (tensor->domains[i] != other->domains[i]) {
		check = false;
	    }
	}
        return check;
    } else {
	return false;
    }
    return false;
}

bool check_tensor_type(Tensor* tensor, Tensor* other) {
    if (tensor->type[0] == other->type[0]) {
	return true;
    } else {
	return false;
    }
    return false;
}
    
/**
void init_cpu_tensor(Tensor* tensor, unsigned int size) {

    tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->data = (short*)malloc(size * sizeof(short));
    tensor->size[0] = size;
}
**/

void randomize_tensor_wrapper(Tensor* tensor, Tps_number* lower_bound, Tps_number* upper_bound, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!(lower_bound->type[0] == upper_bound->type[0])) {
	printf("Error: randomize bounds are not same type\n");
	printf("lower bounds type was: %d\n", lower_bound->type[0]);
	printf("upper bounds type was: %d\n", upper_bound->type[0]);
	return;
    }
    unsigned int* tmpsize = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(tmpsize, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (tensor->type[0] == 1) {
	//Tensor* temp = create_tensor(tensor->dims, tensor->domains, tensor->type);
	//copy_device_to_cpu_tensor(tensor, temp);
	//for (int i = 0; i < (temp->size)[0]; i++) {
	//    temp->data_short[i] = randomize_short(lower_bound->nshort, upper_bound->nshort);
	//}

	//printf("checking what data_short at 0 is... %d\n", data_short[0]);
        //printf("Error 1 maybe: %s\n", cudaGetErrorString(err));

	/*
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_short<<<1, tmpsize[0]>>>(tensor->size, tensor->data_short, lower_bound->nshort, upper_bound->nshort, result->data_short);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_short<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, lower_bound->nshort, upper_bound->nshort, result->data_short);
	} else {
	    limit_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, lower_bound->nshort, upper_bound->nshort, result->data_short);
	}
	*/
	//copy_cpu_to_device_tensor(temp, result);
	printf("part 1\n");
	short* device_lower_bound = NULL;
	short* device_upper_bound = NULL;
	cudaMalloc((void**) &device_lower_bound, sizeof(short));
	cudaMalloc((void**) &device_upper_bound, sizeof(short));
	cudaMemcpy(device_lower_bound, lower_bound->nshort, sizeof(short), cudaMemcpyHostToDevice);
	cudaMemcpy(device_upper_bound, upper_bound->nshort, sizeof(short), cudaMemcpyHostToDevice);
	short* data_short = randomize_block_short(tmpsize);
	cudaError err = cudaMemcpy(result->data_short, data_short, sizeof(short) * tmpsize[0], cudaMemcpyHostToDevice);
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_short<<<1, tmpsize[0]>>>(tensor->size, result->data_short, device_lower_bound, device_upper_bound, result->data_short);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_short<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, result->data_short, device_lower_bound, device_upper_bound, result->data_short);
	} else {
	    limit_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->data_short, device_lower_bound, device_upper_bound, result->data_short);
	}
	cudaDeviceSynchronize();
	free(data_short);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	int* device_lower_bound = NULL;
	int* device_upper_bound = NULL;
	cudaMalloc((void**) &device_lower_bound, sizeof(int));
	cudaMalloc((void**) &device_upper_bound, sizeof(int));
	cudaMemcpy(device_lower_bound, lower_bound->nint, sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(device_upper_bound, upper_bound->nint, sizeof(int), cudaMemcpyHostToDevice);
	int* data_int = randomize_block_int(tmpsize);
	cudaError err = cudaMemcpy(result->data_int, data_int, sizeof(int) * tmpsize[0], cudaMemcpyHostToDevice);
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_int<<<1, tmpsize[0]>>>(tensor->size, result->data_int, device_lower_bound, device_upper_bound, result->data_int);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_int<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, result->data_int, device_lower_bound, device_upper_bound, result->data_int);
	} else {
	    limit_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->data_int, device_lower_bound, device_upper_bound, result->data_int);
	}
	cudaDeviceSynchronize();
	free(data_int);

	int* data_int= randomize_int(tmpsize, lower_bound->nint, upper_bound->nint);
	cudaError err = cudaMemcpy(result->data_int, data_int, sizeof(int) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_int);
    } else if (tensor->type[0] == 3) {
	float* device_lower_bound = NULL;
	float* device_upper_bound = NULL;
	cudaMalloc((void**) &device_lower_bound, sizeof(float));
	cudaMalloc((void**) &device_upper_bound, sizeof(float));
	cudaMemcpy(device_lower_bound, lower_bound->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(device_upper_bound, upper_bound->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	float* data_float = randomize_block_float(tmpsize);
	cudaError err = cudaMemcpy(result->data_float, data_float, sizeof(float) * tmpsize[0], cudaMemcpyHostToDevice);
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_float<<<1, tmpsize[0]>>>(tensor->size, result->data_float, device_lower_bound, device_upper_bound, result->data_float);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_float<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, result->data_float, device_lower_bound, device_upper_bound, result->data_float);
	} else {
	    limit_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->data_float, device_lower_bound, device_upper_bound, result->data_float);
	}
	cudaDeviceSynchronize();
	free(data_float);

	float* data_float= randomize_float(tmpsize, lower_bound->nfloat, upper_bound->nfloat);
	cudaError err = cudaMemcpy(result->data_float, data_float, sizeof(float) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_float);
    } else if (tensor->type[0] == 4) {
	double* device_lower_bound = NULL;
	double* device_upper_bound = NULL;
	cudaMalloc((void**) &device_lower_bound, sizeof(double));
	cudaMalloc((void**) &device_upper_bound, sizeof(double));
	cudaMemcpy(device_lower_bound, lower_bound->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(device_upper_bound, upper_bound->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	double* data_double = randomize_block_double(tmpsize);
	cudaError err = cudaMemcpy(result->data_double, data_double, sizeof(double) * tmpsize[0], cudaMemcpyHostToDevice);
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_double<<<1, tmpsize[0]>>>(tensor->size, result->data_double, device_lower_bound, device_upper_bound, result->data_double);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_double<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, result->data_double, device_lower_bound, device_upper_bound, result->data_double);
	} else {
	    limit_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->data_double, device_lower_bound, device_upper_bound, result->data_double);
	}
	cudaDeviceSynchronize();
	free(data_double);

	double* data_double= randomize_double(tmpsize, lower_bound->ndouble, upper_bound->ndouble);
	cudaError err = cudaMemcpy(result->data_double, data_double, sizeof(double) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_double);
    } else if (tensor->type[0] == 5) {
	long* device_lower_bound = NULL;
	long* device_upper_bound = NULL;
	cudaMalloc((void**) &device_lower_bound, sizeof(long));
	cudaMalloc((void**) &device_upper_bound, sizeof(long));
	cudaMemcpy(device_lower_bound, lower_bound->nlong, sizeof(long), cudaMemcpyHostToDevice);
	cudaMemcpy(device_upper_bound, upper_bound->nlong, sizeof(long), cudaMemcpyHostToDevice);
	long* data_long = randomize_block_long(tmpsize);
	cudaError err = cudaMemcpy(result->data_long, data_long, sizeof(long) * tmpsize[0], cudaMemcpyHostToDevice);
	if (tmpsize[0] < THREADS_PER_BLOCK) {
	    limit_tensor_long<<<1, tmpsize[0]>>>(tensor->size, result->data_long, device_lower_bound, device_upper_bound, result->data_long);
	} else if (tmpsize[0] / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    limit_tensor_long<<<get_device_dim(tmpsize[0]), THREADS_PER_BLOCK>>>(tensor->size, result->data_long, device_lower_bound, device_upper_bound, result->data_long);
	} else {
	    limit_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->data_long, device_lower_bound, device_upper_bound, result->data_long);
	}
	cudaDeviceSynchronize();
	free(data_long);

	long* data_long= randomize_long(tmpsize, lower_bound->nlong, upper_bound->nlong);
	cudaError err = cudaMemcpy(result->data_long, data_long, sizeof(long) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_long);
    }
    free(tmpsize);
}

void randomize_range_unique_tensor_wrapper(Tensor* tensor, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int* tmpsize = (unsigned int*) malloc(sizeof(unsigned int));
    cudaMemcpy(tmpsize, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int* step = (unsigned int*) malloc(sizeof(unsigned int));
    step[0] = 1;
    if (tensor->type[0] == 1) {
	short* elements = (short*) malloc(sizeof(short) * tmpsize[0]);
	short* data_short = (short*) malloc(sizeof(short) * tmpsize[0]);
	short* lower_bound = (short*) malloc(sizeof(short));
	short* upper_bound = (short*) malloc(sizeof(short));
	lower_bound[0] = 0;
	for (int i = 0; i < tmpsize[0]; i++) {
	    elements[i] = i;
	}
	for (int i = 0; i < tmpsize[0]; i++) {
	    upper_bound[0] = tmpsize[0] - 1 - i;
	    short* get = randomize_short(step, lower_bound, upper_bound);
	    data_short[i] = elements[(int)get[0]];
	    elements[data_short[i]] = elements[tmpsize[0] - 1 - i];
	}
	cudaError err = cudaMemcpy(result->data_short, data_short, sizeof(short) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_short);
	free(elements);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	int* elements = (int*) malloc(sizeof(int) * tmpsize[0]);
	int* data_int= (int*) malloc(sizeof(int) * tmpsize[0]);
	int* lower_bound = (int*) malloc(sizeof(int));
	int* upper_bound = (int*) malloc(sizeof(int));
	lower_bound[0] = 0;
	for (int i = 0; i < tmpsize[0]; i++) {
	    elements[i] = i;
	}
	for (int i = 0; i < tmpsize[0]; i++) {
	    upper_bound[0] = tmpsize[0] - 1 - i;
	    int* get = randomize_int(step, lower_bound, upper_bound);
	    data_int[i] = elements[get[0]];
	    elements[data_int[i]] = elements[tmpsize[0] - 1 - i];
	}
	cudaError err = cudaMemcpy(result->data_int, data_int, sizeof(int) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_int);
	free(elements);
    } else if (tensor->type[0] == 3) {
	float* elements = (float*) malloc(sizeof(float) * tmpsize[0]);
	float* data_float= (float*) malloc(sizeof(float) * tmpsize[0]);
	float* lower_bound = (float*) malloc(sizeof(float));
	float* upper_bound = (float*) malloc(sizeof(float));
	lower_bound[0] = 0;
	for (int i = 0; i < tmpsize[0]; i++) {
	    elements[i] = i;
	}
	for (int i = 0; i < tmpsize[0]; i++) {
	    upper_bound[0] = tmpsize[0] - 1 - i;
	    float* get = randomize_float(step, lower_bound, upper_bound);
	    data_float[i] = elements[(int)get[0]];
	    elements[(int)data_float[i]] = elements[tmpsize[0] - 1 - i];
	}
	cudaError err = cudaMemcpy(result->data_float, data_float, sizeof(float) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_float);
	free(elements);
    } else if (tensor->type[0] == 4) {
	double* elements = (double*) malloc(sizeof(double) * tmpsize[0]);
	double* data_double = (double*) malloc(sizeof(double) * tmpsize[0]);
	double* lower_bound = (double*) malloc(sizeof(double));
	double* upper_bound = (double*) malloc(sizeof(double));
	lower_bound[0] = 0;
	for (int i = 0; i < tmpsize[0]; i++) {
	    elements[i] = i;
	}
	for (int i = 0; i < tmpsize[0]; i++) {
	    upper_bound[0] = tmpsize[0] - 1 - i;
	    double* get = randomize_double(step, lower_bound, upper_bound);
	    data_double[i] = elements[(long)get[0]];
	    elements[(long)data_double[i]] = elements[tmpsize[0] - 1 - i];
	}
	cudaError err = cudaMemcpy(result->data_double, data_double, sizeof(double) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_double);
	free(elements);
    } else if (tensor->type[0] == 5) {
	long* elements = (long*) malloc(sizeof(long) * tmpsize[0]);
	long* data_long= (long*) malloc(sizeof(long) * tmpsize[0]);
	long* lower_bound = (long*) malloc(sizeof(long));
	long* upper_bound = (long*) malloc(sizeof(long));
	lower_bound[0] = 0;
	for (int i = 0; i < tmpsize[0]; i++) {
	    elements[i] = i;
	}
	for (int i = 0; i < tmpsize[0]; i++) {
	    upper_bound[0] = tmpsize[0] - 1 - i;
	    long* get = randomize_long(step, lower_bound, upper_bound);
	    data_long[i] = elements[get[0]];
	    elements[data_long[i]] = elements[tmpsize[0] - 1 - i];
	}
	cudaError err = cudaMemcpy(result->data_long, data_long, sizeof(long) * tmpsize[0], cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
	free(data_long);
	free(elements);
    }
    free(tmpsize);
    free(step);
}

/** extern "C" **/ void negate_tensor_wrapper(Tensor* tensor, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		negate_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		negate_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	    } else {
		negate_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		negate_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		negate_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, result->data_int);
	    } else {
		negate_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		negate_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		negate_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, result->data_float);
	    } else {
		negate_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		negate_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		negate_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, result->data_double);
	    } else {
		negate_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		negate_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		negate_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, result->data_long);
	    } else {
		negate_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_add_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_add_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_add_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_add_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_add_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_add_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_add_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_add_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_add_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    } else {
		vector_add_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_add_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_add_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_add_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_add_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_add_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_add_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_sub_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sub_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sub_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_sub_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sub_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sub_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_sub_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sub_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sub_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    } else {
		vector_sub_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sub_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sub_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_sub_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sub_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sub_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_sub_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_mul_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_mul_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_mul_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_mul_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_mul_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_mul_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_mul_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_mul_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_mul_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    } else {
		vector_mul_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_mul_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_mul_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_mul_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_mul_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_mul_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_mul_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_div_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    unsigned int size = 0;
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_div_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_div_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_div_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_div_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_div_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_div_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_div_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, vectors->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_div_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, vectors->data_float,  result->data_float);
	    } else {
		vector_div_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, vectors->data_float,  result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_div_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_div_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_div_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_div_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_div_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_div_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_gate_wrapper( Tensor* tensor,  Tensor* other,  Tensor* vectors,  Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_gate_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_gate_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_gate_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_gate_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_gate_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_gate_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_gate_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, other->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_gate_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    } else {
		vector_gate_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, other->data_float,  result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_gate_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_gate_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_gate_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_gate_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_gate_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_gate_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void zeros_tensor_wrapper( Tensor* tensor) {
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		zeros_tensor_short<<<1, size>>>(tensor->size, tensor->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		zeros_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short);
	    } else {
		zeros_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		zeros_tensor_int<<<1, size>>>(tensor->size, tensor->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		zeros_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int);
	    } else {
		zeros_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		zeros_tensor_float<<<1, size>>>(tensor->size, tensor->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		zeros_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float);
	    } else {
		zeros_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		zeros_tensor_double<<<1, size>>>(tensor->size, tensor->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		zeros_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double);
	    } else {
		zeros_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		zeros_tensor_long<<<1, size>>>(tensor->size, tensor->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		zeros_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long);
	    } else {
		zeros_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void ones_tensor_wrapper( Tensor* tensor) {
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		ones_tensor_short<<<1, size>>>(tensor->size, tensor->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		ones_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short);
	    } else {
		ones_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		ones_tensor_int<<<1, size>>>(tensor->size, tensor->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		ones_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int);
	    } else {
		ones_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		ones_tensor_float<<<1, size>>>(tensor->size, tensor->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		ones_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float);
	    } else {
		ones_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		ones_tensor_double<<<1, size>>>(tensor->size, tensor->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		ones_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double);
	    } else {
		ones_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		ones_tensor_long<<<1, size>>>(tensor->size, tensor->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		ones_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long);
	    } else {
		ones_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

/** extern "C" **/ void vector_sort_tensor_wrapper( Tensor* tensor, Tensor* vectors,  Tensor* result)  {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sort_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, vectors->data_short, result->data_short);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sort_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, vectors->data_short, result->data_short);
	    } else {
		vector_sort_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, vectors->data_short, result->data_short);
	    }
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sort_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, vectors->data_int, result->data_int);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sort_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, vectors->data_int, result->data_int);
	    } else {
		vector_sort_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, vectors->data_int, result->data_int);
	    }
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sort_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, vectors->data_float, result->data_float);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sort_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, vectors->data_float,  result->data_float);
	    } else {
		vector_sort_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, vectors->data_float, result->data_float);
	    }
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sort_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, vectors->data_double, result->data_double);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sort_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, vectors->data_double,  result->data_double);
	    } else {
		vector_sort_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, vectors->data_double,  result->data_double);
	    }
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	    if (size < THREADS_PER_BLOCK) {
		vector_sort_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, vectors->data_long, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		vector_sort_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, vectors->data_long, result->data_long);
	    } else {
		vector_sort_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, vectors->data_long, result->data_long);
	    }
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaDeviceSynchronize();
}

void print_tensor_ct_wrapper(Tensor* tensor) {
    if (check_if_cuda_tensor(tensor)) {
	printf("Error: tensor device mismatch in print_tensor_ct_wrapper.\n");
    }
    if (tensor->type[0] == 1) {
	for (int i = 0; i < tensor->size[0]; i++) {
	    printf("Index: %u, value: %s\n", i, tensor->data_short[i]);
	}
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	for (int i = 0; i < tensor->size[0]; i++) {
	    printf("Index: %u, value: %i\n", i, tensor->data_int[i]);
	}
    } else if (tensor->type[0] == 3) {
	for (int i = 0; i < tensor->size[0]; i++) {
	    printf("Index: %u, value: %f\n", i, tensor->data_float[i]);
	}
    } else if (tensor->type[0] == 4) {
	for (int i = 0; i < tensor->size[0]; i++) {
	    printf("Index: %u, value: %f\n", i, tensor->data_double[i]);
	}
    } else if (tensor->type[0] == 5) {
	for (int i = 0; i < tensor->size[0]; i++) {
	    printf("Index: %u, value: %i\n", i, tensor->data_long[i]);
	}
    } else {
    }
}

/** extern "C" **/ void print_tensor_wrapper( Tensor* tensor) {
    //tensor = set_device_to_cpu_tensor(tensor);
    //print_tensor_ct_wrapper(tensor);
    //tensor = set_cpu_to_device_tensor(tensor);
    //printf("printing from within print_tensor_wrapper\n");
    
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error 1 maybe: %s\n", cudaGetErrorString(err));
    
    //printf("Error: %s\n", cudaGetErrorString(err));
    //printf("Tensor size: %d\n", size);
    
    if (tensor->type[0] == 1) {
	short* data_temp = (short*) malloc(sizeof(short) * size);
	err = cudaMemcpy(data_temp, tensor->data_short, sizeof(short) * size, cudaMemcpyDeviceToHost);
	err = cudaDeviceSynchronize();
	for (int i = 0; i < size; i++) {
	    printf("Index: %i, value: %d\n", i, data_temp[i]);
	}
	free(data_temp);
	//printf("made it to the end\n");


	//print_tensor_short<<<1, size>>>(tensor->size, tensor->data_short);
    }
    if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	int* data_temp = (int*) malloc(sizeof(int) * size);
	err = cudaMemcpy(data_temp, tensor->data_int, sizeof(int) * size, cudaMemcpyDeviceToHost);
	err = cudaDeviceSynchronize();
	for (int i = 0; i < size; i++) {
	    printf("Index: %i, value: %i\n", i, data_temp[i]);
	}
	free(data_temp);
	//print_tensor_int<<<1, size>>>(tensor->size, tensor->data_int);
	//err = cudaDeviceSynchronize();
    }
    if (tensor->type[0] == 3) {
	float* data_temp = (float*) malloc(sizeof(float) * size);
	err = cudaMemcpy(data_temp, tensor->data_float, sizeof(float) * size, cudaMemcpyDeviceToHost);
	err = cudaDeviceSynchronize();
	for (int i = 0; i < size; i++) {
	    printf("Index: %i, value: %f\n", i, data_temp[i]);
	}
	free(data_temp);
	//print_tensor_float<<<1, size>>>(tensor->size, tensor->data_float);
	//err = cudaDeviceSynchronize();
    }
    if (tensor->type[0] == 4) {
	double* data_temp = (double*) malloc(sizeof(double) * size);
	err = cudaMemcpy(data_temp, tensor->data_double, sizeof(double) * size, cudaMemcpyDeviceToHost);
	err = cudaDeviceSynchronize();
	for (int i = 0; i < size; i++) {
	    printf("Index: %i, value: %f\n", i, data_temp[i]);
	}
	free(data_temp);
	//print_tensor_double<<<1, size>>>(tensor->size, tensor->data_double);
	//err = cudaDeviceSynchronize();
    }
    if (tensor->type[0] == 5) {
	long* data_temp = (long*) malloc(sizeof(long) * size);
	err = cudaMemcpy(data_temp, tensor->data_long, sizeof(int) * size, cudaMemcpyDeviceToHost);
	err = cudaDeviceSynchronize();
	for (int i = 0; i < size; i++) {
	    printf("Index: %i, value: %l\n", i, data_temp[i]);
	}
	free(data_temp);
	//print_tensor_long<<<1, size>>>(tensor->size, tensor->data_long);
	//err = cudaDeviceSynchronize();
    }
    
}


/** extern "C" **/ void fill_tensor_wrapper( Tensor* tensor, Tps_number* value) {

    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    err = cudaDeviceSynchronize();
    if (tensor->type[0] == 1) {
	short* device_value;
	cudaMalloc((void**) &device_value, sizeof(short));
	cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	err = cudaDeviceSynchronize();
	if (size < THREADS_PER_BLOCK) {
	    fill_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    fill_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value);
	} else {
	    fill_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	int* device_value;
	cudaMalloc((void**) &device_value, sizeof(int));
	cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
	err = cudaDeviceSynchronize();
	    if (size < THREADS_PER_BLOCK) {
		fill_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		fill_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value);
	    } else {
		fill_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value);
	    }
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	float* device_value;
	cudaMalloc((void**) &device_value, sizeof(float));
	cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	err = cudaDeviceSynchronize();
	if (size < THREADS_PER_BLOCK) {
	    fill_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    fill_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value);
	} else {
	    fill_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	double* device_value;
	cudaMalloc((void**) &device_value, sizeof(double));
	cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	err = cudaDeviceSynchronize();
	if (size < THREADS_PER_BLOCK) {
	    fill_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    fill_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value);
	} else {
	    fill_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	long* device_value;
	cudaMalloc((void**) &device_value, sizeof(long));
	cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	err = cudaDeviceSynchronize();
	if (size < THREADS_PER_BLOCK) {
	    fill_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    fill_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value);
	} else {
	    fill_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void set_tensor_wrapper( Tensor* tensor, unsigned int* index, Tps_number* value) {
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int* device_index;
    err = cudaMalloc((void**) &device_index, sizeof(unsigned int));
    err = cudaMemcpy(device_index, index, sizeof(unsigned int), cudaMemcpyHostToDevice);
    if (tensor->type[0] == 1) {
	//printf("testing set tensor wrapper...\n");
	short* device_value;
        err = cudaMalloc((void**) &device_value, sizeof(short));
	//printf("Error: %s\n", cudaGetErrorString(err));
	err = cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	//printf("Error: %s\n", cudaGetErrorString(err));
	//printf("wrapper should be sending this number down... %d\n", value->nshort[0]);
	if (size < THREADS_PER_BLOCK) {
	    set_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    set_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_index, device_value);
	} else {
	    set_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaFree(device_index);
	cudaFree(device_value);
	//cudaFree(device_index);
	//cudaFree(device_value);
    } else if (tensor->type[0] == 2 || tensor->type[0]) {
	int* device_value;
	cudaMalloc((void**) &device_value, sizeof(int));
	cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    set_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    set_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_index, device_value);
	} else {
	    set_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaFree(device_index);
	cudaFree(device_value);
    } else if (tensor->type[0] == 3) {
	float* device_value;
	cudaMalloc((void**) &device_value, sizeof(float));
	cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    set_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    set_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_index, device_value);
	} else {
	    set_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaFree(device_index);
	cudaFree(device_value);
    } else if (tensor->type[0] == 4) {
	double* device_value;
	cudaMalloc((void**) &device_value, sizeof(double));
	cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    set_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    set_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_index, device_value);
	} else {
	    set_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaFree(device_index);
	cudaFree(device_value);
    } else if (tensor->type[0] == 5) {
	long* device_value;
	cudaMalloc((void**) &device_value, sizeof(long));
	cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    set_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    set_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_index, device_value);
	} else {
	    set_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaFree(device_index);
	cudaFree(device_value);
    }
}

/** extern "C" **/ void get_tensor_value_wrapper( Tensor* tensor, unsigned int* index, Tps_number* value) {


    cudaError_t err = cudaGetLastError();
    unsigned int size = 0;
    err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    unsigned int* device_index = NULL;
    err = cudaMalloc((void**) &device_index, sizeof(unsigned int));
    //printf("Error: %s\n", cudaGetErrorString(err));
    err = cudaMemcpy(device_index, index, sizeof(unsigned int), cudaMemcpyHostToDevice);

    if (tensor->type[0] == 1) {
	short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	if (size < THREADS_PER_BLOCK) {
	    get_tensor_value_short<<<1, size>>>(tensor->size, tensor->data_short, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    get_tensor_value_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_index, device_value);
	} else {
	    get_tensor_value_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_index, device_value);
	}
	cudaDeviceSynchronize();
	err = cudaMemcpy(value->nshort, device_value, sizeof(short), cudaMemcpyDeviceToHost);
	//printf("Error: %s\n", cudaGetErrorString(err));
	err = cudaGetLastError();
	//printf("Error: %s\n", cudaGetErrorString(err));
	err = cudaFree(device_value);
	//printf("Error: %s\n", cudaGetErrorString(err));
	err = cudaFree(device_index);
	//printf("Error: %s\n", cudaGetErrorString(err));
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	int* device_value = NULL;
	cudaMalloc((void**) &device_value, sizeof(int));
	if (index[0] < size) {
	    get_tensor_value_int<<<1, 1>>>(tensor->size, tensor->data_int, device_index, device_value);
	}
	if (size < THREADS_PER_BLOCK) {
	    get_tensor_value_int<<<1, size>>>(tensor->size, tensor->data_int, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    get_tensor_value_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_index, device_value);
	} else {
	    get_tensor_value_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaMemcpy(value->nint, device_value, sizeof(int), cudaMemcpyDeviceToHost);
	err = cudaGetLastError();
	cudaFree(device_value);
	cudaFree(device_index);
    } else if (tensor->type[0] == 3) {
	float* device_value = NULL;
	cudaMalloc((void**) &device_value, sizeof(float));
	if (size < THREADS_PER_BLOCK) {
	    get_tensor_value_float<<<1, size>>>(tensor->size, tensor->data_float, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    get_tensor_value_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_index, device_value);
	} else {
	    get_tensor_value_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaMemcpy(value->nfloat, device_value, sizeof(float), cudaMemcpyDeviceToHost);
	err = cudaGetLastError();
	cudaFree(device_value);
	cudaFree(device_index);
    } else if (tensor->type[0] == 4) {
	double* device_value = NULL;
	cudaMalloc((void**) &device_value, sizeof(double));
	if (size < THREADS_PER_BLOCK) {
	    get_tensor_value_double<<<1, size>>>(tensor->size, tensor->data_double, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    get_tensor_value_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_index, device_value);
	} else {
	    get_tensor_value_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaMemcpy(value->ndouble, device_value, sizeof(double), cudaMemcpyDeviceToHost);
	err = cudaGetLastError();
	cudaFree(device_value);
	cudaFree(device_index);
    } else if (tensor->type[0] == 5) {
	long* device_value = NULL;
	cudaMalloc((void**) &device_value, sizeof(long));
	if (size < THREADS_PER_BLOCK) {
	    get_tensor_value_long<<<1, size>>>(tensor->size, tensor->data_long, device_index, device_value);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    get_tensor_value_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_index, device_value);
	} else {
	    get_tensor_value_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_index, device_value);
	}
	cudaDeviceSynchronize();
	cudaMemcpy(value->nlong, device_value, sizeof(long), cudaMemcpyDeviceToHost);
	err = cudaGetLastError();
	cudaFree(device_value);
	cudaFree(device_index);
    }
}

/** extern "C" **/ void add_tensor_wrapper( Tensor* tensor,  Tensor* other,  Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(result, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(other, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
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
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(result, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(other, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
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
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(result, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(other, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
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
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(result, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_greater_equals(other, tensor)) {
	printf("Tensor size mismatch error.\n");
	return;
    }

    unsigned int size = 0;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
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
/** extern "C" **/ void add_scalar_tensor_wrapper(Tensor* tensor, Tps_number* value, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    add_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(int));
	err = cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    add_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(float));
	err = cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    add_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(double));
	err = cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    add_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    add_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    add_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
        long* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(long));
	err = cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	    if (size < THREADS_PER_BLOCK) {
		add_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    } else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
		add_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    } else {
		add_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	    }
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void sub_scalar_tensor_wrapper(Tensor* tensor, Tps_number* value, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    sub_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(int));
	err = cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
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
	err = cudaMalloc((void**) &device_value, sizeof(float));
	err = cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    sub_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(double));
	err = cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    sub_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
        long* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(long));
	err = cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    sub_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    sub_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    sub_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void mul_scalar_tensor_wrapper(Tensor* tensor, Tps_number* value, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    mul_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(int));
	err = cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    mul_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(float));
	err = cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    mul_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(double));
	err = cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    mul_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
        long* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(long));
	err = cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    mul_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    mul_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    mul_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void div_scalar_tensor_wrapper(Tensor* tensor, Tps_number* value, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }

    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    //case short
    if (tensor->type[0] == 1) {
        short* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(short));
	err = cudaMemcpy(device_value, value->nshort, sizeof(short), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	} else {
	    div_scalar_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, device_value, result->data_short);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        int* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(int));
	err = cudaMemcpy(device_value, value->nint, sizeof(int), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	} else {
	    div_scalar_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, device_value, result->data_int);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
        float* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(float));
	err = cudaMemcpy(device_value, value->nfloat, sizeof(float), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	} else {
	    div_scalar_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, device_value, result->data_float);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
        double* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(double));
	err = cudaMemcpy(device_value, value->ndouble, sizeof(double), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	} else {
	    div_scalar_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, device_value, result->data_double);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
        long* device_value = NULL;
	err = cudaMalloc((void**) &device_value, sizeof(long));
	err = cudaMemcpy(device_value, value->nlong, sizeof(long), cudaMemcpyHostToDevice);
	if (size < THREADS_PER_BLOCK) {
	    div_scalar_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    div_scalar_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	} else {
	    div_scalar_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, device_value, result->data_long);
	}
	cudaFree(device_value);
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void transpose_tensor_wrapper(Tensor* tensor, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //printf("Error: %s\n", cudaGetErrorString(err));
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    //print_tensor_wrapper(tensor);
	    //print_tensor_wrapper(result);
	    transpose_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    transpose_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	} else {
	    transpose_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//print_tensor_wrapper(tensor);
	//print_tensor_wrapper(result);
	//printf("Error: %s\n", cudaGetErrorString(err));
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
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

/**
void sum_tensor_wrapper(Tensor* tensor, short* result) {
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

 void mean_tensor_wrapper(Tensor* tensor, short* result) {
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


void max_tensor_wrapper(Tensor* tensor, short* result) {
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

void min_tensor_wrapper(Tensor* tensor, short* result) {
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

void gradient_tensor_wrapper(Tensor* tensor, unsigned int* gradient_dim, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    //unsigned int index = 0;
    //unsigned int device_dims;
    //cudaError_t err = cudaMemcpy(&device_dims, tensor->dims, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //unsigned int device_domains;
    //err = cudaMemcpy(&device_domains, tensor->domains, (sizeof(unsigned int) * tensor->dims[0]), cudaMemcpyDeviceToHost);
    //unsigned int device_gradient_dim;
    //err = cudaMemcpy(&device_gradient_dim, gradient_dim, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //, (sizeof(unsigned int) * (10 + tensor->dims[0] + (size * tensor->dims[0]))) + (sizeof(short) * 2 * tensor->size[0])
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int* indices = (unsigned int*) malloc(sizeof(unsigned int) * size);
    unsigned int* index = (unsigned int*) malloc(sizeof(unsigned int));
    index[0] = 0;
    for (int i = 0; i < size; i++) {
	//printf("index %u\n", index[0]);
	/*
	unsigned int leftover = index;
        for (int i = tensor->dims[0] - 1; i >= 0; i--) {
            unsigned int count = 0;
            unsigned int temp = 0;
            unsigned int temp2 = 1;
            for (int j = i - 1; j >= 0; j--) {
                temp2 *= tensor->domains[j];
                count++;
            }
            temp *= temp2;
            while (temp <= leftover) {
                temp += temp2;
                count++;
            }
            if (temp > leftover) {
                count--;
            }
	    leftover -= temp - temp2;
	    printf("the leftovers are now %u\n", leftover);
	    printf("but the count is at %u\n", count);
            indices[(index * tensor->dims[0]) + i] = count;
	    //printf("and indices at the value we want ends up as %u\n", indices[(index * tensor->dims[0]) + i - 1]);
        }
	*/

	//printf("what vector looks like outside get_vector_from_index: %u\n", index[0]);
	unsigned int* vector = get_vector_from_index(tensor->dims, tensor->domains, index);
	//printf("next the indices at index %u is set to %u\n", index, indices[(index * tensor->dims[0]) + gradient_dim[0] - 1]);
	//printf("at first vector[0] is... %u\n", vector[0]);
	vector[gradient_dim[0] - 1] += 1;
	//printf("vector @ the gradient direction is... %u\n", vector[gradient_dim[0] - 1]);
	if (vector[gradient_dim[0] - 1] > tensor->domains[gradient_dim[0] - 1]) {
	    vector[gradient_dim[0] - 1] = 0;
	    //printf("it went higher than the size so it now is... %u\n", vector[gradient_dim[0] -1]);
	}
	//if (indices[index * gradient_dim[0]] > gradient_dim[0]) {
	//    indices[index * gradient_dim[0]] = 0;
	//}
	//printf("then the indices at index %u is set to %u\n", index, indices[index * tensor->dims[0] + gradient_dim[0] - 1]);
	unsigned int* new_index = get_index_from_vector(tensor->dims, tensor->domains, vector);
	//printf("The index we ended up with from that new vector is... %u\n", new_index[0]);
	indices[index[0]] = new_index[0];
	index[0] += 1;
    }
    unsigned int* device_indices = NULL;
    err = cudaMalloc((void**) &device_indices, sizeof(unsigned int) * size);
    err = cudaMemcpy(device_indices, indices, sizeof(unsigned int) * size, cudaMemcpyHostToDevice);

    //unsigned int* device_scale = NULL;
    //cudaMalloc((void**) &device_scale, sizeof(unsigned int));
    //cudaMemcpy(device_scale, scale_factor, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    gradient_tensor_short<<<1, size>>>(tensor->size, device_indices, tensor->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gradient_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_short, result->data_short);
	} else {
	    gradient_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    gradient_tensor_int<<<1, size>>>(tensor->size, device_indices, tensor->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gradient_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_int, result->data_int);
	} else {
	    gradient_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    gradient_tensor_float<<<1, size>>>(tensor->size, device_indices, tensor->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gradient_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_float, result->data_float);
	} else {
	    gradient_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    gradient_tensor_double<<<1, size>>>(tensor->size, device_indices, tensor->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gradient_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_double, result->data_double);
	} else {
	    gradient_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    gradient_tensor_long<<<1, size>>>(tensor->size, device_indices, tensor->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gradient_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_long, result->data_long);
	} else {
	    gradient_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, device_indices, tensor->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaFree(device_indices);
    cudaDeviceSynchronize();
    free(index);
    free(indices);
}

/** extern "C" **/ void gate_tensor_wrapper(Tensor* tensor, Tensor* booleans, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, booleans)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, booleans)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    gate_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, booleans->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gate_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, booleans->data_short, result->data_short);
	} else {
	    gate_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, booleans->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    gate_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, booleans->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gate_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, booleans->data_int, result->data_int);
	} else {
	    gate_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, booleans->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    gate_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, booleans->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gate_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, booleans->data_float, result->data_float);
	} else {
	    gate_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, booleans->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    gate_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, booleans->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gate_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, booleans->data_double, result->data_double);
	} else {
	    gate_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, booleans->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    gate_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, booleans->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    gate_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, booleans->data_long, result->data_long);
	} else {
	    gate_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, booleans->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void vector_resize_tensor_wrapper(Tensor* tensor, Tensor* vectors, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, vectors)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, vectors)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    vector_resize_tensor_short<<<1, size>>>(tensor->size, result->size, tensor->data_short, vectors->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    vector_resize_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_short, vectors->data_short, result->data_short);
	} else {
	    vector_resize_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_short, vectors->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    vector_resize_tensor_int<<<1, size>>>(tensor->size, result->size, tensor->data_int, vectors->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    vector_resize_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_int, vectors->data_int, result->data_int);
	} else {
	    vector_resize_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_int, vectors->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    vector_resize_tensor_float<<<1, size>>>(tensor->size, result->size, tensor->data_float, vectors->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    vector_resize_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_float, vectors->data_float, result->data_float);
	} else {
	    vector_resize_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_float, vectors->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    vector_resize_tensor_double<<<1, size>>>(tensor->size, result->size, tensor->data_double, vectors->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    vector_resize_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_double, vectors->data_double, result->data_double);
	} else {
	    vector_resize_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_double, vectors->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    vector_resize_tensor_long<<<1, size>>>(tensor->size, result->size, tensor->data_long, vectors->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    vector_resize_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_long, vectors->data_long, result->data_long);
	} else {
	    vector_resize_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, tensor->data_long, vectors->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void lesser_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else {
	    lesser_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else {
	    lesser_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else {
	    lesser_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else {
	    lesser_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else {
	    lesser_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void greater_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    greater_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else {
	    greater_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    greater_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else {
	    greater_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    greater_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else {
	    greater_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    greater_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else {
	    greater_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    greater_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else {
	    greater_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void lesser_equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_equals_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_equals_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else {
	    lesser_equals_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_equals_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_equals_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else {
	    lesser_equals_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_equals_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_equals_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else {
	    lesser_equals_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_equals_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_equals_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else {
	    lesser_equals_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    lesser_equals_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    lesser_equals_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else {
	    lesser_equals_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void greater_equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    greater_equals_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_equals_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else {
	    greater_equals_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    greater_equals_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_equals_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else {
	    greater_equals_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    greater_equals_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_equals_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else {
	    greater_equals_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    greater_equals_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_equals_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else {
	    greater_equals_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    greater_equals_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    greater_equals_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else {
	    greater_equals_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void equals_tensor_wrapper(Tensor* tensor, Tensor* other, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_type(tensor, other)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, other)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    //case short
    if (tensor->type[0] == 1) {
	if (size < THREADS_PER_BLOCK) {
	    equals_tensor_short<<<1, size>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    equals_tensor_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	} else {
	    equals_tensor_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_short, other->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size < THREADS_PER_BLOCK) {
	    equals_tensor_int<<<1, size>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    equals_tensor_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	} else {
	    equals_tensor_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_int, other->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size < THREADS_PER_BLOCK) {
	    equals_tensor_float<<<1, size>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    equals_tensor_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	} else {
	    equals_tensor_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_float, other->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size < THREADS_PER_BLOCK) {
	    equals_tensor_double<<<1, size>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    equals_tensor_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	} else {
	    equals_tensor_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_double, other->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size < THREADS_PER_BLOCK) {
	    equals_tensor_long<<<1, size>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    equals_tensor_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	} else {
	    equals_tensor_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, tensor->data_long, other->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
}

/** extern "C" **/ void tensor_enlarge_wrapper(Tensor* tensor, unsigned int* scale_factor, Tensor* result) {
    if (!check_tensor_type(tensor, result)) {
	printf("Tensor type mismatch error.\n");
	return;
    }
    if (!check_tensor_size_equals(tensor, result)) {
	printf("Tensor size mismatch error.\n");
	return;
    }
    unsigned int size;
    cudaError_t err = cudaMemcpy(&size, tensor->size, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int* device_scale = NULL;
    cudaMalloc((void**) &device_scale, sizeof(unsigned int));
    cudaMemcpy(device_scale, scale_factor, sizeof(unsigned int), cudaMemcpyHostToDevice);
    //case short
    if (tensor->type[0] == 1) {
	if (size / THREADS_PER_BLOCK == 0) {
	    tensor_enlarge_short<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data_short, result->data_short);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    tensor_enlarge_short<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_short, result->data_short);
	} else {
	    tensor_enlarge_short<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_short, result->data_short);
	}
	err = cudaDeviceSynchronize();
	//case int includes case default
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
	if (size / THREADS_PER_BLOCK == 0) {
	    tensor_enlarge_int<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data_int, result->data_int);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    tensor_enlarge_int<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_int, result->data_int);
	} else {
	    tensor_enlarge_int<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_int, result->data_int);
	}
	err = cudaDeviceSynchronize();
	//case float
    } else if (tensor->type[0] == 3) {
	if (size / THREADS_PER_BLOCK == 0) {
	    tensor_enlarge_float<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data_float, result->data_float);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    tensor_enlarge_float<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_float, result->data_float);
	} else {
	    tensor_enlarge_float<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_float, result->data_float);
	}
	err = cudaDeviceSynchronize();
	//case double
    } else if (tensor->type[0] == 4) {
	if (size / THREADS_PER_BLOCK == 0) {
	    tensor_enlarge_double<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data_double, result->data_double);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    tensor_enlarge_double<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_double, result->data_double);
	} else {
	    tensor_enlarge_double<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_double, result->data_double);
	}
	err = cudaDeviceSynchronize();
	//case long
    } else if (tensor->type[0] == 5) {
	if (size / THREADS_PER_BLOCK == 0) {
	    tensor_enlarge_long<<<1, size>>>(tensor->size, result->size, device_scale, tensor->data_long, result->data_long);
	} else if (size / THREADS_PER_BLOCK < BLOCKS_MAXIMUM) {
	    tensor_enlarge_long<<<get_device_dim(size), THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_long, result->data_long);
	} else {
	    tensor_enlarge_long<<<BLOCKS_MAXIMUM, THREADS_PER_BLOCK>>>(tensor->size, result->size, device_scale, tensor->data_long, result->data_long);
	}
	err = cudaDeviceSynchronize();
    } else {
	//error out maybe
    }
    cudaFree(device_scale);
    cudaDeviceSynchronize();
}

