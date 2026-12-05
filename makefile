#SHELL = /bin/bash
CC = g++
CXX = nvcc
DEBUGFLAGS =
FLAGS =  -I/usr/local/cuda/include -L/usr/local/cuda/lib64
CFLAGS =  #--std=c++11
CUDAFLAGS = -Xcompiler -fPIC -Xcompiler -static -arch=sm_86 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_87,code=sm_87 -gencode=arch=compute_86,code=compute_86
RELEASEFLAGS =
LDFLAGS = -shared
TARGETFLAGS = #--output-directory $(TARGETDIR)
OBJTARFLAGS = #--output-directory $(BUILDDIR)$(OBJDIR)
GCCFLAGS =
EXTRA_CUDA_FLAGS = -fPIC
FINAL_CUDA_FLAGS = -L/usr/local/cuda/lib64 -lcudart

SOURCES = tensorplus.c
CUSOURCES = tensor.cu
HEADERS = defines.h includes.h
OBJECTS = tensorplus.o
CUOBJS = tensor.o
TARGET = tps.so
TARGETMAC = tps.dylib
TARGETWIN = tps.dll

RM= $(shell rm -f)
CP= $(shell cp -f)
MV= $(shell mv)
CMD= sh
BUILDSCRIPT= build.sh
TARGETDIR = bin/
SOURCEDIR = lib/
BUILDDIR = build/
OBJDIR = objects/
MAKEDIRS = $(shell mkdir -p)
INSTALLDIR = src/tensorplus/
INSTALL = tps.so
PYINSTALL = $(shell uv build --wheel)

all: clean build install #$(TARGET) $(TARGETDIR)$(TARGETMAC) $(TARGETDIR)$(TARGETWIN)

#$(TARGETDIR)$(TARGETMAC): $(BUILDDIR)$(OBJDIR)$(OBJECTS) $(BUILDDIR)$(OBJDIR)$(CUOBJS)
#	$(CC) $(CFLAGS) $(EXTRA_CUDA_FLAGS) $(DEBUGFLAGS) $(LDFLAGS) $(GCCFLAGS) -o $(TARGETDIR)$(TARGETMAC) $(BUILDDIR)$(OBJDIR)$(OBJECTS) $(BUILDDIR)$(OBJDIR)$(CUOBJS) $(FLAGS) 

#$(TARGETDIR)$(TARGETWIN): $(BUILDDIR)$(OBJDIR)$(OBJECTS) $(BUILDDIR)$(OBJDIR)$(CUOBJS)
#	$(CC) $(CFLAGS) $(EXTRA_CUDA_FLAGS) $(DEBUGFLAGS) $(LDFLAGS) $(GCCFLAGS)   -o $(TARGETDIR)$(TARGETWIN) $(BUILDDIR)$(OBJDIR)$(OBJECTS) $(BUILDDIR)$(OBJDIR)$(CUOBJS) $(FLAGS) 

build: $(TARGET)

$(TARGET): $(OBJECTS) $(CUOBJS)
	$(CC) $(CFLAGS) $(EXTRA_CUDA_FLAGS) $(DEBUGFLAGS) $(LDFLAGS) $(GCCFLAGS) -o $(TARGET) $(OBJECTS) $(CUOBJS) $(FLAGS) $(FINAL_CUDA_FLAGS)

$(CUOBJS): $(SOURCEDIR)$(CUSOURCES)
	$(LD_PRELOAD)$(CXX) $(CFLAGS) $(DEBUGFLAGS) $(LDFLAGS) $(GCCFLAGS) $(OBJTARFLAGS) $(CUDAFLAGS) -c $(SOURCEDIR)$(CUSOURCES) $(FLAGS)

$(OBJECTS): $(SOURCEDIR)$(SOURCES)
	$(CC) $(CFLAGS) $(EXTRA_CUDA_FLAGS) $(DEBUGFLAGS) $(LDFLAGS) $(GCCFLAGS) $(OBJTARFLAGS) -c $(SOURCEDIR)$(SOURCES) $(FLAGS)

clean:
	$(RM) $(TARGET) $(OBJECTS) $(CUOBJS)

install:
	$(RM) $(INSTALLDIR)$(INSTALL)
	$(MV) $(TARGET) $(INSTALLDIR)$(INSTALL)
	#$(CP) $(TARGETDIR)$(TARGETMAC) $(INSTALLDIR)$(TARGETMAC)
	#$(CP) $(TARGETDIR)$(TARGETWIN) $(INSTALLDIR)$(TARGETWIN)
	$(PYINSTALL)
