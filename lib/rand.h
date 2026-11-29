#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

void randomize_short(short* value);
/**
void randomize_int(int* value);
void randomize_uint(unsigned int* value);
void randomize_float(float* value);
void randomize_double(double* value);
void randomize_long(long* value);
**/

void randomize_short(short*& value, unsigned int* size, short* lower_bound, short* upper_bound) {
    char* seeds = (char*) malloc(sizeof(char) * 2 * size[0]);
    FILE* seedfile;
    try {
        seedfile = fopen("/dev/urandom", "r");
        fread(&seeds, sizeof(char) * 2 * size[0], 1, seedfile);
        fclose(seedfile);
    } catch {
        //try to use windows logic here, then mac after if that also doesnt work

        //otherwise, we're unable to find randomness and so must return without 
        //doing anything more
        return;
    }
    short* shortarray = malloc(sizeof(char) * size[0]);
    for (int i = 0; i < size[0]; i++) {
        srand(seeds[i])
        shortarray[i] = ((short)rand() % (upper_bound - lower_bound + 1)) + lower_bound;
    }
    free(seeds);
    value = shortarray;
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
