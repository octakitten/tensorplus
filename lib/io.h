//need to write and read files to disk
//so that we can save data stored in tensors for later
//
//we'll need to make a specific file type so we can recognize which files are ours
//
//we'll also need to implement safeguards to prevent accidentally running unsafe or unknown code when we
//bring things in off of disk into memory

//whatever includes i need i'm not sure yet
#pragma once
#include <dirent.h>
#include <stdio.h>
//#include <string.h>
#include <regex.h>
#include "tensor.h"

//.tpss is going to be the filename i'll save these as
//it'll include some number of values in a batch per file
//so that filesizes dont get out of control

typedef struct {
    char* path;
    unsigned int size;
} tpss_file_path;

typedef struct {
    tpss_file_path* paths;
    unsigned int num_files;
} tpss_file_list;

int save_tensor_to_tpss_short(unsigned int* dims, unsigned int* domains, unsigned int* size, short* data, char* filepath, unsigned int len) {

    /*
    printf("save tensor pt 1\n");
    char* filepath2 = (char*) malloc(sizeof(char) * (len + 6));
    memcpy(filepath2, filepath, len);
    printf("save tensor pt 2\n");
    filepath2[len] = '.';
    filepath2[len + 1] = 't';
    filepath2[len + 2] = 'p';
    filepath2[len + 3] = 's';
    filepath2[len + 4] = 's';
    filepath2[len + 5] = '\0';
    printf("save tensor pt 3\n");
    */

    FILE *tpss_file = fopen(filepath, "wb");
    //printf("save tensor pt 4\n");
    if (tpss_file == NULL) {
        //error
        return -1;
    }
    unsigned int type = 1;
    fwrite(dims, sizeof(unsigned int), 1, tpss_file);
    fwrite(domains, sizeof(unsigned int), 1, tpss_file);
    fwrite(size, sizeof(unsigned int), 1, tpss_file);
    fwrite(&type, sizeof(unsigned int), 1, tpss_file);
    fwrite(data, sizeof(short), size[0], tpss_file);
    //printf("save tensor pt 5\n");

    fclose(tpss_file);
    //printf("save tensor pt 6\n");
    return 0;
}

int save_tensor_to_tpss_int(unsigned int* dims, unsigned int* domains, unsigned int* size, int* data, char* filepath) {

    /*
    char* filepath2 = (char*) malloc(sizeof(filepath) + (sizeof(char) * 6));
    unsigned int length = (unsigned int) (sizeof(filepath) / sizeof(char));
    memcpy(filepath2, filepath, length);
    filepath2[length] = '.';
    filepath2[length + 1] = 't';
    filepath2[length + 2] = 'p';
    filepath2[length + 3] = 's';
    filepath2[length + 4] = 's';
    filepath2[length + 5] = '\0';
    */
    FILE *tpss_file = fopen(filepath, "wb");
    if (tpss_file == NULL) {
        //error
        return -1;
    }
    unsigned int type = 2;
    fwrite(dims, sizeof(unsigned int), 1, tpss_file);
    fwrite(domains, sizeof(unsigned int), 1, tpss_file);
    fwrite(size, sizeof(unsigned int), 1, tpss_file);
    fwrite(&type, sizeof(unsigned int), 1, tpss_file);
    fwrite(data, sizeof(int), size[0], tpss_file);

    fclose(tpss_file);
    return 0;
}

int save_tensor_to_tpss_float(unsigned int* dims, unsigned int* domains, unsigned int* size, float* data, char* filepath) {

    /*
    char* filepath2 = (char*) malloc(sizeof(filepath) + (sizeof(char) * 5));
    unsigned int length = (unsigned int) (sizeof(filepath) / sizeof(char));
    memcpy(filepath2, filepath, length);
    filepath2[length -1] = '.';
    filepath2[length] = 't';
    filepath2[length+ 1] = 'p';
    filepath2[length+ 2] = 's';
    filepath2[length+ 3] = 's';
    filepath2[length+ 4] = '\0';
    */
    FILE *tpss_file = fopen(filepath, "wb");
    if (tpss_file == NULL) {
        //error
        return -1;
    }
    unsigned int type = 3;
    fwrite(dims, sizeof(unsigned int), 1, tpss_file);
    fwrite(domains, sizeof(unsigned int), 1, tpss_file);
    fwrite(size, sizeof(unsigned int), 1, tpss_file);
    fwrite(&type, sizeof(unsigned int), 1, tpss_file);
    fwrite(data, sizeof(float), size[0], tpss_file);

    fclose(tpss_file);
    return 0;
}

int save_tensor_to_tpss_double(unsigned int* dims, unsigned int* domains, unsigned int* size, double* data, char* filepath) {

    /*
    char* filepath2 = (char*) malloc(sizeof(filepath) + (sizeof(char) * 5));
    unsigned int length = (unsigned int) (sizeof(filepath) / sizeof(char));
    memcpy(filepath2, filepath, length);
    filepath2[length -1] = '.';
    filepath2[length] = 't';
    filepath2[length+ 1] = 'p';
    filepath2[length+ 2] = 's';
    filepath2[length+ 3] = 's';
    filepath2[length+ 4] = '\0';
    */
    FILE *tpss_file = fopen(filepath, "wb");
    if (tpss_file == NULL) {
        //error
        return -1;
    }
    unsigned int type = 4;
    fwrite(dims, sizeof(unsigned int), 1, tpss_file);
    fwrite(domains, sizeof(unsigned int), 1, tpss_file);
    fwrite(size, sizeof(unsigned int), 1, tpss_file);
    fwrite(&type, sizeof(unsigned int), 1, tpss_file);
    fwrite(data, sizeof(double), size[0], tpss_file);

    fclose(tpss_file);
    return 0;
}

int save_tensor_to_tpss_long(unsigned int* dims, unsigned int* domains, unsigned int* size, long* data, char* filepath) {

    /*
    char* filepath2 = (char*) malloc(sizeof(filepath) + (sizeof(char) * 5));
    unsigned int length = (unsigned int) (sizeof(filepath) / sizeof(char));
    memcpy(filepath2, filepath, length);
    filepath2[length -1] = '.';
    filepath2[length] = 't';
    filepath2[length+ 1] = 'p';
    filepath2[length+ 2] = 's';
    filepath2[length+ 3] = 's';
    filepath2[length+ 4] = '\0';
    */
    FILE *tpss_file = fopen(filepath, "wb");
    if (tpss_file == NULL) {
        //error
        return -1;
    }
    unsigned int type = 5;
    fwrite(dims, sizeof(unsigned int), 1, tpss_file);
    fwrite(domains, sizeof(unsigned int), 1, tpss_file);
    fwrite(size, sizeof(unsigned int), 1, tpss_file);
    fwrite(&type, sizeof(unsigned int), 1, tpss_file);
    fwrite(data, sizeof(long), size[0], tpss_file);

    fclose(tpss_file);
    return 0;
}

Tensor* read_tensor_from_tpss(char* filepath, unsigned int len) {
/*
    printf(filepath);
    printf("step 1\n");
    //char* filepath2 = (char*) malloc(sizeof(filepath) + (sizeof(char) * 5));
    //printf(filepath2);
    printf("step 2\n");
    //unsigned int length = (unsigned int) (sizeof(filepath) / sizeof(char));
    //memcpy(filepath2, filepath, len);
    printf("step 3\n");
    
    filepath2[length] = '.';
    filepath2[length + 1] = 't';
    filepath2[length + 2] = 'p';
    filepath2[length + 3] = 's';
    filepath2[length + 4] = 's';
    filepath2[length + 5] = '\0';
    */
    //printf("step 4\n");
    FILE* tpss_file = fopen(filepath, "rb");
    if (tpss_file == NULL) {
        //error out
    }
    //printf("step 5\n");
    Tensor* tensor = (Tensor*) malloc(sizeof(Tensor));
    tensor->dims = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->domains = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->size = (unsigned int*) malloc(sizeof(unsigned int));
    tensor->type = (unsigned int*) malloc(sizeof(unsigned int));
    //printf("step 6\n");
    fread(tensor->dims, sizeof(unsigned int), 1, tpss_file);
    fread(tensor->domains, sizeof(unsigned int), 1, tpss_file);
    fread(tensor->size, sizeof(unsigned int), 1, tpss_file);
    fread(tensor->type, sizeof(unsigned int), 1, tpss_file);
    /*
    printf("step 7\n");
    printf("dims: %d\n", tensor->dims[0]);
    printf("domains: %d\n", tensor->domains);
    printf("size: %d\n", tensor->size);
    printf("type: %d\n", tensor->type);
    */

    if (tensor->type[0] == 1) {
        tensor->data_short = (short*) malloc(sizeof(short) * tensor->size[0]);
        fread(tensor->data_short, sizeof(short), tensor->size[0], tpss_file);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        tensor->data_int = (int*) malloc(sizeof(int) * tensor->size[0]);
        fread(tensor->data_int, sizeof(int), tensor->size[0], tpss_file);
    } else if (tensor->type[0] == 3) {
        tensor->data_float = (float*) malloc(sizeof(float)* tensor->size[0]);
        fread(tensor->data_float, (sizeof(float) * tensor->size[0]), tensor->size[0], tpss_file);
    } else if (tensor->type[0] == 4) {
        tensor->data_double= (double*) malloc(sizeof(double)* tensor->size[0]);
        fread(tensor->data_double, (sizeof(double)* tensor->size[0]), tensor->size[0], tpss_file);
    } else if (tensor->type[0] == 5) {
        tensor->data_long = (long*) malloc(sizeof(long)* tensor->size[0]);
        fread(tensor->data_long, (sizeof(long) * tensor->size[0]), tensor->size[0], tpss_file);
    } else {
        //error here
    }
    //printf("step 8\n");
    return tensor;
}

tpss_file_list list_tpss_files_in_dir(char* directory) {
    tpss_file_list list;
    list.num_files = 0;
    list.paths->path = directory;
    DIR* dir;
    struct dirent *ent;
    regex_t regex;
    int err = regcomp(&regex, ".tpss", 0);
    if ((dir = opendir(directory)) != NULL ) {
        while ((ent = readdir(dir)) != NULL) {
            if (regexec(&regex, ent->d_name, 0, NULL, 0) == 1) {
                list.paths[list.num_files].path = (char*) malloc(sizeof(ent->d_name));
                list.paths[list.num_files].size = (unsigned int) (sizeof(ent->d_name) / sizeof(char));
                memcpy(list.paths[list.num_files].path, ent->d_name, list.paths[list.num_files].size);
                //list->paths[list.num_files]->path[0] = ent->d_name;
                list.num_files += 1;
            }
        }
    }
    closedir(dir);
    return list;
}
