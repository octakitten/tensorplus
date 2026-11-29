#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <iostream>
#include <random>

void randomize_short(short* value);
/**void randomize_int(int* value);
void randomize_uint(unsigned int* value);
void randomize_float(float* value);
void randomize_double(double* value);
void randomize_long(long* value);
**/

void randomize_short(short*& value, unsigned int* size, short* lower_bound, short* upper_bound) {
    std::random_device thing;
    std::mt19937 generate(thing());
    std::uniform_short_distribution<short> distr(lower_bound[0], upper_bound[0]);
    char* shortarray = malloc(sizeof(short) * size[0]);
    for (int i = 0; i < size[0]; i++) {
        shortarray[i] = distr(generate);
    }
    value = shortarray;
}

