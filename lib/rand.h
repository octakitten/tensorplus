#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

//void randomize_short(short*& value, short* lower_bound, short* upper_bound);
/**
void randomize_int(int* value);
void randomize_uint(unsigned int* value);
void randomize_float(float* value);
void randomize_double(double* value);
void randomize_long(long* value);
**/

short* randomize_block_short(unsigned int* num) {
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    short* ret_val = (short*) malloc(sizeof(short) * num[0]);
    //printf("entering rejection sampling loop...\n");
    if (read(fileopener, &ret_val[0], sizeof(short) * num[0]) != (sizeof(short) * num[0])) {
        printf("Failed to get random data properly\n");
        close(fileopener);
    }
    close(fileopener);
    return ret_val;
}

int* randomize_block_int(unsigned int* num) {
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    int* ret_val = (int*) malloc(sizeof(int) * num[0]);
    //printf("entering rejection sampling loop...\n");
    if (read(fileopener, &ret_val[0], sizeof(int) * num[0]) != (sizeof(int) * num[0])) {
        printf("Failed to get random data properly\n");
        close(fileopener);
    }
    close(fileopener);
    return ret_val;
}

float* randomize_block_float(unsigned int* num) {
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    float* ret_val = (float*) malloc(sizeof(float) * num[0]);
    //printf("entering rejection sampling loop...\n");
    if (read(fileopener, &ret_val[0], sizeof(float) * num[0]) != (sizeof(float) * num[0])) {
        printf("Failed to get random data properly\n");
        close(fileopener);
    }
    close(fileopener);
    return ret_val;
}

double* randomize_block_double(unsigned int* num) {
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    double* ret_val = (double*) malloc(sizeof(double) * num[0]);
    //printf("entering rejection sampling loop...\n");
    if (read(fileopener, &ret_val[0], sizeof(double) * num[0]) != (sizeof(double) * num[0])) {
        printf("Failed to get random data properly\n");
        close(fileopener);
    }
    close(fileopener);
    return ret_val;
}

long* randomize_block_long(unsigned int* num) {
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    long* ret_val = (long*) malloc(sizeof(long) * num[0]);
    //printf("entering rejection sampling loop...\n");
    if (read(fileopener, &ret_val[0], sizeof(long) * num[0]) != (sizeof(long) * num[0])) {
        printf("Failed to get random data properly\n");
        close(fileopener);
    }
    close(fileopener);
    return ret_val;
}




short* randomize_short(unsigned int* num, short* lower_bound, short* upper_bound) {
    //printf("printing from within randomize_short\n");
    //char* seeds = (char*) malloc(sizeof(short));
    if (lower_bound[0] == upper_bound[0]) {
        //printf("error in randomization: lower bound equals upper bound. returning upper bound.\n");
        return upper_bound;
    }
    if (lower_bound[0] > upper_bound[0]) {
        //printf("error in randomization: lower bound is higher than upper bound. returning upper bound.\n");
        return upper_bound;
    }
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    //printf("line 2\n");
    short* ret_val = (short*) malloc(sizeof(short) * num[0]);
    //printf("entering rejection sampling loop...\n");
    for (int i = 0; i < num[0]; i++) {
        if (read(fileopener, &ret_val[i], sizeof(short)) != sizeof(short)) {
            printf("Failed to get random data properly\n");
            close(fileopener);
        }
        if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
            if (ret_val[i] > (upper_bound[0] - lower_bound[0])) {
                ret_val[i] = (ret_val[i] % (upper_bound[0] - lower_bound[0])) + lower_bound[i];
            }
            if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
                i--;
            }
        } else {
            //printf("randomized to %d\n", ret_val[i]);
        }
    }
    //FILE* seedfile = fopen("/dev/urandom", "r");
    //printf("line 3\n");
    //fread(&seeds, sizeof(short), 1, seedfile);
    //printf("line 4\n");
    close(fileopener);
    //printf("random short is: %d\n", ret_val);
    //printf("line 4\n");
        //try to use windows logic here, then mac after if that also doesnt work

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
    //short* shortarray = (short*) malloc(sizeof(short));
    //srand(seed);
    //
    //ret_val = ((ret_val % (upper_bound[0] - lower_bound[0])) + lower_bound[0]);
    //
    //printf("random short (in range) is: %d\n", ret_val);
    //printf("line 5\n");
    return ret_val;
}

int* randomize_int(unsigned int* num, int* lower_bound, int* upper_bound) {
    if (lower_bound[0] == upper_bound[0]) {
        //printf("error in randomization: lower bound equals upper bound. returning upper bound.\n");
        return upper_bound;
    }
    if (lower_bound[0] > upper_bound[0]) {
        //printf("error in randomization: lower bound is higher than upper bound. returning upper bound.\n");
        return upper_bound;
    }
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    int* ret_val = (int*) malloc(sizeof(int) * num[0]);
    for (int i = 0; i < num[0]; i++) {
        if (read(fileopener, &ret_val[i], sizeof(int)) != sizeof(int)) {
            printf("Failed to get random data properly\n");
            close(fileopener);
        }
        if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
            if (ret_val[i] > (upper_bound[0] - lower_bound[0])) {
                ret_val[i] = (ret_val[i] % (upper_bound[0] - lower_bound[0])) + lower_bound[i];
            }
            if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
                i--;
            }
        } else {
        }
    }
    close(fileopener);
    return ret_val;
}

float* randomize_float(unsigned int* num, float* lower_bound, float* upper_bound) {
    if (lower_bound[0] == upper_bound[0]) {
        //printf("error in randomization: lower bound equals upper bound. returning upper bound.\n");
        return upper_bound;
    }
    if (lower_bound[0] > upper_bound[0]) {
        //printf("error in randomization: lower bound is higher than upper bound. returning upper bound.\n");
        return upper_bound;
    }
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    float* ret_val = (float*) malloc(sizeof(float) * num[0]);
    for (int i = 0; i < num[0]; i++) {
        if (read(fileopener, &ret_val[i], sizeof(float)) != sizeof(float)) {
            printf("Failed to get random data properly\n");
            close(fileopener);
        }
        if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
            i--;
        } else {
        }
    }
    close(fileopener);
    //ret_val = ((ret_val % (upper_bound[0] - lower_bound[0])) + lower_bound[0]);
    return ret_val;
}

double* randomize_double(unsigned int* num, double* lower_bound, double* upper_bound) {
    if (lower_bound[0] == upper_bound[0]) {
        //printf("error in randomization: lower bound equals upper bound. returning upper bound.\n");
        return upper_bound;
    }
    if (lower_bound[0] > upper_bound[0]) {
        //printf("error in randomization: lower bound is higher than upper bound. returning upper bound.\n");
        return upper_bound;
    }
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    double* ret_val = (double*) malloc(sizeof(double) * num[0]);
    for (int i = 0; i < num[0]; i++) {
        if (read(fileopener, &ret_val[i], sizeof(double)) != sizeof(double)) {
            printf("Failed to get random data properly\n");
            close(fileopener);
        }
        if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
            i--;
        } else {
        }
    }
    close(fileopener);
    //ret_val = ((ret_val % (upper_bound[0] - lower_bound[0])) + lower_bound[0]);
    return ret_val;
}

long* randomize_long(unsigned int* num, long* lower_bound, long* upper_bound) {
    if (lower_bound[0] == upper_bound[0]) {
        //printf("error in randomization: lower bound equals upper bound. returning upper bound.\n");
        return upper_bound;
    }
    if (lower_bound[0] > upper_bound[0]) {
        //printf("error in randomization: lower bound is higher than upper bound. returning upper bound.\n");
        return upper_bound;
    }
    int fileopener = open("/dev/urandom", O_RDONLY);
    if (fileopener < 0) {
        printf("Failed to open /dev/urandom\n");
    }
    long* ret_val = (long*) malloc(sizeof(long) * num[0]);
    for (int i = 0; i < num[0]; i++) {
        if (read(fileopener, &ret_val[i], sizeof(long)) != sizeof(long)) {
            printf("Failed to get random data properly\n");
            close(fileopener);
        }
        if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
            if (ret_val[i] > (upper_bound[0] - lower_bound[0])) {
                ret_val[i] = (ret_val[i] % (upper_bound[0] - lower_bound[0])) + lower_bound[i];
            }
            if (ret_val[i] < lower_bound[0] || ret_val[i] > upper_bound[0]) {
                i--;
            }
        } else {
        }
    }
    close(fileopener);
    return ret_val;
}

/**
void randomize_int(int*& value, unsigned int* size) {
    char* seeds = malloc(sizeof(char) * 4 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work
        //TODO: figure out randomness on windows

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    fread(&seeds, sizeof(char) * 4 * size[0], 1, seedfile);
    fclose(seedfile);

    int* intarray = malloc(sizeof(int) * size[0]);
    for (int i = 0; i < size[0]; i++) {
        intarray[i] = srand(seeds[i]);
    }

    free(seeds);
    value = intarray;
}

void randomize_uint(unsigned int*& value, unsigned int* size) {
    char* seeds = malloc(sizeof(char) * 4 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work
        //TODO: figure out randomness on windows

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    fread(&seeds, sizeof(char) * 4 * size[0], 1, seedfile);
    fclose(seedfile);

    char* uintarray = malloc(sizeof(char) * 4 * size[0]);
    for (int i = 0; i < size[0]; i++) {
        uintarray[i] = srand(seeds[i]);
    }

    free(seeds);
    value = uintarray;
}

void randomize_float(float*& value, unsigned int* size) {
    char* seeds = malloc(sizeof(char) * 4 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work
        //TODO: figure out randomness on windows

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    fread(&seeds, sizeof(char) * 4 * size[0], 1, seedfile);
    fclose(seedfile);

    char* floatarray = malloc(sizeof(char) * 4 * size[0]);
    for (int i = 0; i < size[0]; i++) {
        floatarray[i] = srand(seeds[i]);
    }

    free(seeds);
    value = floatarray;
}

void randomize_double(double*& value, unsigned int* size) {
    char* seeds = malloc(sizeof(char) * 8 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work
        //TODO: figure out randomness on windows

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    fread(&seeds, sizeof(char) * 8 * size[0], 1, seedfile);
    fclose(seedfile);

    char* doublearray = malloc(sizeof(char) * 8 * size[0]);
    for (int i = 0; i < size[0]; i++) {
        doublearray[i] = srand(seeds[i]);
    }

    free(seeds);
    value = doublearray;
}

void randomize_long(long*& value, unsigned int* size) {
    char* seeds = malloc(sizeof(char) * 8 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work
        //TODO: figure out randomness on windows

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    fread(&seeds, sizeof(char) * 8 * size[0], 1, seedfile);
    fclose(seedfile);

    char* longarray = malloc(sizeof(char) * 8 * size[0]);
    for (int i = 0; i < size[0]; i++) {
        longarray[i] = srand(seeds[i]);
    }

    free(seeds);
    value = longarray;
}
**/
