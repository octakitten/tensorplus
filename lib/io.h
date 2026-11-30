//need to write and read files to disk
//so that we can save data stored in tensors for later
//
//we'll need to make a specific file type so we can recognize which files are ours
//
//we'll also need to implement safeguards to prevent accidentally running unsafe or unknown code when we
//bring things in off of disk into memory

//whatever includes i need i'm not sure yet
#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <regex.h>

//.tpss is going to be the filename i'll save these as
//it'll include some number of values in a batch per file
//so that filesizes dont get out of control

typedef struct {
    char* path;
    char** files;
    unsigned int num_files;
} Tpss_file_list;

int save_tensor_to_tpss(unsigned int* size, short* data, char* filepath) {
    
}

Tensor* read_tensor_from_tpss(char* filepath) {

}

Tpss_file_list list_tpss_files_in_dir(char* directory) {
    Tpss_file_list list;
    list.num_files = 0;
    list->path = directory;
    DIR* dir;
    struct dirent *ent;
    regex_t regex;
    int err = regcomp(&regex, ".tpss", 0);

    if ((dir = opendir(directory != NULL ) {
        while ((ent = readdir(dir) != NULL) {
            if (regexec(&regex, ent->d_name, 0, NULL, 0) == 1) {
                list->files[list.num_files] = (char*) malloc(sizeof(ent->d_name));
                list->files[list.num_files][0] = ent->d_name;
                list.num_files += 1;
            }
        }
    }
    closedir(dir);
    return list;
}
