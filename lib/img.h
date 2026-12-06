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
#include <png.h>
