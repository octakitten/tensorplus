// this is a difficult one
// i need to read image files in and then
// process them into tensors somehow
//
// that means i need to read the image file
// byte by byte and figure out where 
// everything goes and so on
//
// what a nightmare
//
// lets look at the png spec sheet first i guess?
// as i understand it there are various little
// pieces of the file that tell you things you need
// to know like image dimensions and stuff
//
// then once you have everything like that you need
// you can batch process the image's data
//
// first though lets see if we can use libpng for this


short* load_image_data_short(char* bytes, unsigned int size) {
    short* data = (short*) malloc(sizeof(short) * size);
    for (unsigned int i = 0; i < size; i++) {
        data[i] = (short) bytes[i];
    }
    return data;
}

int* load_image_data_int(char* bytes, unsigned int size) {
    int* data = (int*) malloc(sizeof(int) * size);
    for (unsigned int i = 0; i < size; i++) {
        data[i] = (int) bytes[i];
    }
    return data;
}

float* load_image_data_float(char* bytes, unsigned int size) {
    float* data = (float*) malloc(sizeof(float) * size);
    for (unsigned int i = 0; i < size; i++) {
        data[i] = (float) bytes[i];
    }
    return data;
}

double* load_image_data_double(char* bytes, unsigned int size) {
    double* data = (double*) malloc(sizeof(double) * size);
    for (unsigned int i = 0; i < size; i++) {
        data[i] = (double) bytes[i];
    }
    return data;
}

long* load_image_data_long(char* bytes, unsigned int size) {
    long* data = (long*) malloc(sizeof(long) * size);
    for (unsigned int i = 0; i < size; i++) {
        data[i] = (long) bytes[i];
    }
    return data;
}
