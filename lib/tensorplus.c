#define PY_SSIZE_T_CLEAN
#include "python3.14/Python.h"
#include <expat.h>
#include "python3.14/pyexpat.h"
#include "includes.h"

static PyObject * create(PyObject * self, PyObject * args) {
    unsigned int type;
    PyObject * tuple_obj;
    if (!PyArg_ParseTuple(args, "OI", &tuple_obj, &type)) {
        return NULL;
    }
    PyTypeObject* objtype = Py_TYPE(tuple_obj);
    //PyObject_Dump(objtype);
    //PyErr_Print();
    Py_ssize_t dims = PyObject_Length(tuple_obj);
    PyObject * tempdims = PyLong_FromSsize_t(dims);
    unsigned int ndims = PyLong_AsUnsignedLong(tempdims);
    unsigned int* domains = (unsigned int*) malloc(sizeof(unsigned int) * ndims);
    tempdims = PyLong_FromUnsignedLong(ndims - 1);
    dims = PyLong_AsSsize_t(tempdims);
    for (int i = 0; i < ndims; i++) {
        //printf("i bet this is going haywire for...%d\n", i);
        dims = PyLong_AsSsize_t(PyLong_FromUnsignedLong(i));
        PyObject* tmpobj = PyTuple_GetItem(tuple_obj, dims);
        domains[i] = PyLong_AsUnsignedLong(tmpobj);
    }
    //printf("made it past setting domains\n");
    PyErr_Print();
    Tensor* tensor = create_device_tensor(&ndims, domains, &type);
    if (tensor == NULL) return NULL;
    PyErr_Print();
    //printf("well we made it this far...\n");
    free(domains);
    return PyCapsule_New(tensor, "Tensor", NULL);
}

static PyObject * destroy(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    destroy_device_tensor(tensor);
    return Py_BuildValue("");
}

static PyObject * size(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    unsigned int* size = (unsigned int*) malloc(sizeof(unsigned int));
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    get_tensor_size_wrapper(tensor, size);
    PyObject * retval = PyLong_FromUnsignedLong(size[0]);
    free(size);
    return retval;
}


static PyObject * copy(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    copy_tensor(tensor, result);
    return Py_BuildValue("");
}

static PyObject * clone_t(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    clone_tensor(tensor, result);
    return Py_BuildValue("");
}

static PyObject * create_ct(PyObject * self, PyObject * args) {
    unsigned int type;
    PyObject * tuple_obj;
    if (!PyArg_ParseTuple(args, "OI", &tuple_obj, &type)) {
        return NULL;
    }
    Py_ssize_t dims = PyTuple_Size(tuple_obj);
    PyObject * tempdims = PyLong_FromSsize_t(dims);
    unsigned int ndims = PyLong_AsUnsignedLong(tempdims);
    unsigned int* domains = (unsigned int*) malloc(sizeof(unsigned int) * dims);
    for (int i = 0; i < dims; i++) {
        dims = PyLong_AsSsize_t(PyLong_FromUnsignedLong(i));
        domains[i] = PyLong_AsUnsignedLong(PyTuple_GetItem(tuple_obj, dims));
    }
    Tensor* tensor = create_device_tensor(&ndims, domains, &type);
    if (tensor == NULL) return NULL;
    free(domains);
    return PyCapsule_New(tensor, "Tensor", NULL);
}

static PyObject * destroy_ct(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    destroy_tensor(tensor);
    return Py_BuildValue("");
}

static PyObject * zeros(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    zeros_tensor_wrapper(tensor);
    return Py_BuildValue("");
}

static PyObject * ones(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    ones_tensor_wrapper(tensor);
    return Py_BuildValue("");
}

static PyObject * printtn(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    //printf("testing print func\n");
    print_tensor_wrapper(tensor);
    return Py_BuildValue("");
}

static PyObject * fill(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * inval;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &inval)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tps_number* fill_input = (Tps_number*) malloc(sizeof(Tps_number));
    fill_input->type = (unsigned int*) malloc(sizeof(unsigned int));
    fill_input->type[0] = tensor->type[0];
    if (tensor == NULL) return NULL;
    if (tensor->type[0] == 1) {
        fill_input->nshort = (short*) malloc(sizeof(short));
        fill_input->nshort[0] = (short)PyLong_AsInt(inval);
        PyErr_Print();
        //printf("fill error right here\n");
        fill_tensor_wrapper(tensor, fill_input);
        free(fill_input->nshort);
        free(fill_input->type);
        free(fill_input);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        fill_input->nint = (int*) malloc(sizeof(int));
        fill_input->nint[0] = PyLong_AsInt(inval);
        fill_tensor_wrapper(tensor, fill_input);
        free(fill_input->nint);
        free(fill_input->type);
        free(fill_input);
    } else if (tensor->type[0] == 3) {
        fill_input->nfloat = (float*) malloc(sizeof(float));
        fill_input->nfloat[0] = (float) PyFloat_AsDouble(inval);
        fill_tensor_wrapper(tensor, fill_input);
        free(fill_input->nfloat);
        free(fill_input->type);
        free(fill_input);
    } else if (tensor->type[0] == 4) {
        fill_input->ndouble = (double*) malloc(sizeof(double));
        fill_input->ndouble[0] = PyFloat_AsDouble(inval);
        fill_tensor_wrapper(tensor, fill_input);
        free(fill_input->ndouble);
        free(fill_input->type);
        free(fill_input);
    } else if (tensor->type[0] == 5) {
        fill_input->nlong = (long*) malloc(sizeof(long));
        fill_input->nlong[0] = PyLong_AsLong(inval);
        fill_tensor_wrapper(tensor, fill_input);
        free(fill_input->nlong);
        free(fill_input->type);
        free(fill_input);
    } else {
        //abort
    }
    return Py_BuildValue("");
}

static PyObject * set(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject* tuple_obj;
    PyObject* value_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &tuple_obj, &value_obj)) {
        return NULL;
    }

    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Py_ssize_t dims = PyObject_Length(tuple_obj);
    PyObject * tempdims = PyLong_FromSsize_t(dims);
    unsigned int ndims = PyLong_AsUnsignedLong(tempdims);
    tempdims = PyLong_FromUnsignedLong(ndims - 1);
    dims = PyLong_AsSsize_t(tempdims);
    unsigned int* domains = (unsigned int*) malloc(sizeof(unsigned int) * ndims);
    for (int i = 0; i < ndims; i++) {
        dims = PyLong_AsSsize_t(PyLong_FromUnsignedLong((ndims - i - 1)));
        domains[ndims - i - 1] = PyLong_AsUnsignedLong(PyTuple_GetItem(tuple_obj, dims));
        PyErr_Print();
    }
    unsigned int* index = get_index_from_vector(tensor->dims, tensor->domains, domains);
    //printf("number of dimensions should be: %u\n", ndims);
    //printf("index its going to iiiis... %u\n", index[0]);
    if (tensor == NULL) return NULL;
    Tps_number* nset = (Tps_number*) malloc(sizeof(Tps_number));
    nset->type = (unsigned int*) malloc(sizeof(unsigned int));
    nset->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        nset->nshort = (short*) malloc(sizeof(short));
        nset->nshort[0] = (short) PyLong_AsInt(value_obj);
        //printf("checking set for any py errors\n");
        //printf("set should be setting... %d\n", nset->nshort[0]);
        //PyErr_Print();
        set_tensor_wrapper(tensor, index, nset);
        //printf("printing after a set operation...\n");
        //print_tensor_wrapper(tensor);
        free(nset->nshort);
        free(nset->type);
        free(nset);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        nset->nint = (int*) malloc(sizeof(int));
        nset->nint[0] = PyLong_AsInt(value_obj);
        set_tensor_wrapper(tensor, index, nset);
        free(nset->nint);
        free(nset->type);
        free(nset);
    } else if (tensor->type[0] == 3) {
        nset->nfloat = (float*) malloc(sizeof(float));
        nset->nfloat[0] = (float) PyFloat_AsDouble(value_obj);
        set_tensor_wrapper(tensor, index, nset);
        free(nset->nfloat);
        free(nset->type);
        free(nset);
    } else if (tensor->type[0] == 4) {
        nset->ndouble = (double*) malloc(sizeof(double));
        nset->ndouble[0] = PyFloat_AsDouble(value_obj);
        set_tensor_wrapper(tensor, index, nset);
        free(nset->ndouble);
        free(nset->type);
        free(nset);
    } else if (tensor->type[0] == 5) {
        nset->nlong = (long*) malloc(sizeof(long));
        nset->nlong[0] = PyLong_AsLong(value_obj);
        set_tensor_wrapper(tensor, index, nset);
        free(nset->nlong);
        free(nset->type);
        free(nset);
    } else {
        //error handling maybe
    }
    free(domains);
    return Py_BuildValue("");
}

static PyObject * get(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject* tuple_obj;
    Tps_number* value = (Tps_number*) malloc(sizeof(Tps_number));
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &tuple_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");

    Py_ssize_t dims = PyObject_Length(tuple_obj);
    PyObject * tempdims = PyLong_FromSsize_t(dims);
    unsigned int ndims = PyLong_AsUnsignedLong(tempdims);
    tempdims = PyLong_FromUnsignedLong(ndims - 1);
    dims = PyLong_AsSsize_t(tempdims);
    unsigned int* domains = (unsigned int*) malloc(sizeof(unsigned int) * ndims);
    //unsigned int size_check = 1;
    for (int i = 0; i < ndims; i++) {
        dims = PyLong_AsSsize_t(PyLong_FromUnsignedLong((ndims - i - 1)));
        domains[ndims - i - 1] = PyLong_AsUnsignedLong(PyTuple_GetItem(tuple_obj, dims));
        //printf("ndims - i - 1 should be: %u\n", (ndims - i - 1));
        //size_check *= domains[i];
    }
    //printf("we're getting a dim that looks like: %u\n", tensor->dims[0]);
    unsigned int* index  = get_index_from_vector(tensor->dims, tensor->domains, domains);
    if (tensor == NULL) return NULL;
    value->type = (unsigned int*) malloc(sizeof(unsigned int));
    value->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        value->nshort = (short*) malloc(sizeof(short));
        get_tensor_value_wrapper(tensor, index, value);

        PyObject * retval = PyLong_FromInt32((int)value->nshort[0]);
        free(value->nshort);
        free(value->type);
        free(value);
        return retval;
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        value->nint = (int*) malloc(sizeof(int));
        get_tensor_value_wrapper(tensor, index, value);
        PyObject * retval = PyLong_FromInt32((int)value->nint[0]);
        free(value->nint);
        free(value->type);
        free(value);
        return retval;
    } else if (tensor->type[0] == 3) {
        value->nfloat = (float*) malloc(sizeof(float));
        get_tensor_value_wrapper(tensor, index, value);
        PyObject * retval = PyLong_FromInt32((int)value->nfloat[0]);
        free(value->nfloat);
        free(value->type);
        free(value);
        return retval;
    } else if (tensor->type[0] == 4) {
        value->ndouble = (double*) malloc(sizeof(double));
        get_tensor_value_wrapper(tensor, index, value);
        PyObject * retval = PyLong_FromInt32((int)value->ndouble[0]);
        free(value->ndouble);
        free(value->type);
        free(value);
        return retval;
    } else if (tensor->type[0] == 5) {
        value->nlong = (long*) malloc(sizeof(long));
        get_tensor_value_wrapper(tensor, index, value);
        PyObject * retval = PyLong_FromInt32((int)value->nlong[0]);
        free(value->nlong);
        free(value->type);
        free(value);
        return retval;
    } else {
        //error handling maybe
    }
    free(domains);
    free(index);
}

static PyObject * add(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj , "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    add_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * sub(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    sub_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * mul(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    mul_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * div(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    div_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * add_scalar(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * scalar_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &scalar_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    
    Tps_number* scalar = (Tps_number*) malloc(sizeof(Tps_number));
    scalar->type = (unsigned int*) malloc(sizeof(unsigned int));
    scalar->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        scalar->nshort = (short*) malloc(sizeof(short));
        scalar->nshort[0] = (short) PyLong_AsInt(scalar_obj);
        add_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nshort);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        scalar->nint = (int*) malloc(sizeof(int));
        scalar->nint[0] = (int) PyLong_AsInt(scalar_obj);
        add_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nint);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 3) {
        scalar->nfloat = (float*) malloc(sizeof(float));
        scalar->nfloat[0] = (float) PyFloat_AsDouble(scalar_obj);
        add_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nfloat);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 4) {
        scalar->ndouble = (double*) malloc(sizeof(double));
        scalar->ndouble[0] = PyFloat_AsDouble(scalar_obj);
        add_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->ndouble);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 5) {
        scalar->nlong = (long*) malloc(sizeof(long));
        scalar->nlong[0] = PyLong_AsLong(scalar_obj);
        add_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nlong);
        free(scalar->type);
        free(scalar);
    } else {
        //error handling maybe
    }
    return Py_BuildValue("");
}

static PyObject * sub_scalar(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * scalar_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &scalar_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    
    Tps_number* scalar = (Tps_number*) malloc(sizeof(Tps_number));
    scalar->type = (unsigned int*) malloc(sizeof(unsigned int));
    scalar->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        scalar->nshort = (short*) malloc(sizeof(short));
        scalar->nshort[0] = (short) PyLong_AsInt(scalar_obj);
        sub_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nshort);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        scalar->nint = (int*) malloc(sizeof(int));
        scalar->nint[0] = (int) PyLong_AsInt(scalar_obj);
        sub_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nint);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 3) {
        scalar->nfloat = (float*) malloc(sizeof(float));
        scalar->nfloat[0] = (float) PyFloat_AsDouble(scalar_obj);
        sub_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nfloat);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 4) {
        scalar->ndouble = (double*) malloc(sizeof(double));
        scalar->ndouble[0] = PyFloat_AsDouble(scalar_obj);
        sub_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->ndouble);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 5) {
        scalar->nlong = (long*) malloc(sizeof(long));
        scalar->nlong[0] = PyLong_AsLong(scalar_obj);
        sub_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nlong);
        free(scalar->type);
        free(scalar);
    } else {
        //error handling maybe
    }
    return Py_BuildValue("");
}

static PyObject * mul_scalar(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * scalar_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &scalar_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    
    Tps_number* scalar = (Tps_number*) malloc(sizeof(Tps_number));
    scalar->type = (unsigned int*) malloc(sizeof(unsigned int));
    scalar->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        scalar->nshort = (short*) malloc(sizeof(short));
        scalar->nshort[0] = (short) PyLong_AsInt(scalar_obj);
        mul_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nshort);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        scalar->nint = (int*) malloc(sizeof(int));
        scalar->nint[0] = (int) PyLong_AsInt(scalar_obj);
        mul_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nint);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 3) {
        scalar->nfloat = (float*) malloc(sizeof(float));
        scalar->nfloat[0] = (float) PyFloat_AsDouble(scalar_obj);
        mul_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nfloat);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 4) {
        scalar->ndouble = (double*) malloc(sizeof(double));
        scalar->ndouble[0] = PyFloat_AsDouble(scalar_obj);
        mul_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->ndouble);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 5) {
        scalar->nlong = (long*) malloc(sizeof(long));
        scalar->nlong[0] = PyLong_AsLong(scalar_obj);
        mul_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nlong);
        free(scalar->type);
        free(scalar);
    } else {
        //error handling maybe
    }
    return Py_BuildValue("");
}

static PyObject * div_scalar(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * scalar_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &scalar_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    
    Tps_number* scalar = (Tps_number*) malloc(sizeof(Tps_number));
    scalar->type = (unsigned int*) malloc(sizeof(unsigned int));
    scalar->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        scalar->nshort = (short*) malloc(sizeof(short));
        scalar->nshort[0] = (short) PyLong_AsInt(scalar_obj);
        div_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nshort);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        scalar->nint = (int*) malloc(sizeof(int));
        scalar->nint[0] = (int) PyLong_AsInt(scalar_obj);
        div_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nint);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 3) {
        scalar->nfloat = (float*) malloc(sizeof(float));
        scalar->nfloat[0] = (float) PyFloat_AsDouble(scalar_obj);
        div_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nfloat);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 4) {
        scalar->ndouble = (double*) malloc(sizeof(double));
        scalar->ndouble[0] = PyFloat_AsDouble(scalar_obj);
        div_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->ndouble);
        free(scalar->type);
        free(scalar);
    } else if (tensor->type[0] == 5) {
        scalar->nlong = (long*) malloc(sizeof(long));
        scalar->nlong[0] = PyLong_AsLong(scalar_obj);
        div_scalar_tensor_wrapper(tensor, scalar, result);
        free(scalar->nlong);
        free(scalar->type);
        free(scalar);
    } else {
        //error handling maybe
    }
    return Py_BuildValue("");
}

static PyObject * transpose(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    transpose_tensor_wrapper(tensor, result);
    return Py_BuildValue("");
}

/**
static PyObject * sum(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    short* result = (short*) malloc(sizeof(short));
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    sum_tensor_wrapper(tensor, result);
    return PyLong_FromLong(result[0]);
}
**/
/**
static PyObject * max(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    short* result = (short*) malloc(sizeof(short));
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    max_tensor_wrapper(tensor, result);
    return PyLong_FromLong(result[0]);
}

static PyObject * min(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    short* result = (short*) malloc(sizeof(short));
    if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    min_tensor_wrapper(tensor, result);
    return PyLong_FromLong(result[0]);
}
**/

static PyObject * gradient(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    unsigned int* dimension = (unsigned int*) malloc(sizeof(unsigned int));
    if (!PyArg_ParseTuple(args, "OIO", &tensor_obj, dimension, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    gradient_tensor_wrapper(tensor, dimension, result);
    free(dimension);
    return Py_BuildValue("");
}

static PyObject * gate(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * booleans_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &booleans_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* booleans = (Tensor*) PyCapsule_GetPointer(booleans_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (booleans == NULL) return NULL;
    if (result == NULL) return NULL;
    gate_tensor_wrapper(tensor, booleans, result);
    return Py_BuildValue("");
}

static PyObject * vector_sort(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_sort_tensor_wrapper(tensor, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_add(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &other_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_add_wrapper(tensor, other, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_sub(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &other_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_sub_wrapper(tensor, other, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_mul(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &other_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_mul_wrapper(tensor, other, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_div(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &other_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_div_wrapper(tensor, other, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_gate(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * booleans_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &booleans_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* booleans = (Tensor*) PyCapsule_GetPointer(booleans_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (booleans == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_gate_wrapper(tensor, booleans, vectors, result);
    return Py_BuildValue("");
}

static PyObject * vector_resize(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * vectors_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &vectors_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* vectors = (Tensor*) PyCapsule_GetPointer(vectors_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (vectors == NULL) return NULL;
    if (result == NULL) return NULL;
    vector_resize_tensor_wrapper(tensor, vectors, result);
    return Py_BuildValue("");
}

static PyObject * negate(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    negate_tensor_wrapper(tensor, result);
    return Py_BuildValue("");
}

static PyObject * enlarge(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    unsigned int* scale_factor = (unsigned int*) malloc(sizeof(unsigned int));
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OIO", &tensor_obj, scale_factor, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    tensor_enlarge_wrapper(tensor, scale_factor, result);
    free(scale_factor);
    return Py_BuildValue("");
}

static PyObject * lesser(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    lesser_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * greater(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    greater_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * lesser_equals(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    lesser_equals_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * greater_equals(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    greater_equals_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * equals(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * other_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OOO", &tensor_obj, &other_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* other = (Tensor*) PyCapsule_GetPointer(other_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (other == NULL) return NULL;
    if (result == NULL) return NULL;
    equals_tensor_wrapper(tensor, other, result);
    return Py_BuildValue("");
}

static PyObject * randomize(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    PyObject * lower_bound_obj;
    PyObject * upper_bound_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &tensor_obj, &lower_bound_obj, &upper_bound_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    Tps_number* lower_bound = (Tps_number*) malloc(sizeof(Tps_number));
    lower_bound->type = (unsigned int*) malloc(sizeof(unsigned int));
    lower_bound->type[0] = tensor->type[0];
    Tps_number* upper_bound = (Tps_number*) malloc(sizeof(Tps_number));
    upper_bound->type = (unsigned int*) malloc(sizeof(unsigned int));
    upper_bound->type[0] = tensor->type[0];
    if (tensor->type[0] == 1) {
        lower_bound->nshort = (short*) malloc(sizeof(short));
        lower_bound->nshort[0] = (short) PyLong_AsInt(lower_bound_obj);
        upper_bound->nshort = (short*) malloc(sizeof(short));
        upper_bound->nshort[0] = (short) PyLong_AsInt(upper_bound_obj);
        randomize_tensor_wrapper(tensor, lower_bound, upper_bound, result);
        free(lower_bound->nshort);
        free(lower_bound->type);
        free(lower_bound);
        free(upper_bound->nshort);
        free(upper_bound->type);
        free(upper_bound);
    } else if (tensor->type[0] == 2 || tensor->type[0] == 0) {
        lower_bound->nint = (int*) malloc(sizeof(int));
        lower_bound->nint[0] = (int) PyLong_AsInt(lower_bound_obj);
        upper_bound->nint = (int*) malloc(sizeof(int));
        upper_bound->nint[0] = (int) PyLong_AsInt(upper_bound_obj);
        randomize_tensor_wrapper(tensor, lower_bound, upper_bound, result);
        free(lower_bound->nint);
        free(lower_bound->type);
        free(lower_bound);
        free(upper_bound->nint);
        free(upper_bound->type);
        free(upper_bound);
    } else if (tensor->type[0] == 3) {
        lower_bound->nfloat = (float*) malloc(sizeof(float));
        lower_bound->nfloat[0] = (float) PyFloat_AsDouble(lower_bound_obj);
        upper_bound->nfloat = (float*) malloc(sizeof(float));
        upper_bound->nfloat[0] = (float) PyFloat_AsDouble(upper_bound_obj);
        randomize_tensor_wrapper(tensor, lower_bound, upper_bound, result);
        free(lower_bound->nfloat);
        free(lower_bound->type);
        free(lower_bound);
        free(upper_bound->nfloat);
        free(upper_bound->type);
        free(upper_bound);
    } else if (tensor->type[0] == 4) {
        lower_bound->ndouble = (double*) malloc(sizeof(double));
        lower_bound->ndouble[0] = PyFloat_AsDouble(lower_bound_obj);
        upper_bound->ndouble = (double*) malloc(sizeof(double));
        upper_bound->ndouble[0] = PyFloat_AsDouble(upper_bound_obj);
        randomize_tensor_wrapper(tensor, lower_bound, upper_bound, result);
        free(lower_bound->ndouble);
        free(lower_bound->type);
        free(lower_bound);
        free(upper_bound->ndouble);
        free(upper_bound->type);
        free(upper_bound);
    } else if (tensor->type[0] == 5) {
        lower_bound->nlong = (long*) malloc(sizeof(long));
        lower_bound->nlong[0] = PyLong_AsLong(lower_bound_obj);
        upper_bound->nlong = (long*) malloc(sizeof(long));
        upper_bound->nlong[0] = PyLong_AsLong(upper_bound_obj);
        randomize_tensor_wrapper(tensor, lower_bound, upper_bound, result);
        free(lower_bound->nlong);
        free(lower_bound->type);
        free(lower_bound);
        free(upper_bound->nlong);
        free(upper_bound->type);
        free(upper_bound);
    } else {
        //error handling maybe
    }

    //printf("did we make it past this?\n");
    return Py_BuildValue("");
}

static PyObject * rand_range(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * result_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &result_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    Tensor* result = (Tensor*) PyCapsule_GetPointer(result_obj, "Tensor");
    if (tensor == NULL) return NULL;
    if (result == NULL) return NULL;
    randomize_range_unique_tensor_wrapper(tensor, result);

    return Py_BuildValue("");
}

static PyObject * save(PyObject * self, PyObject * args) {
    PyObject * tensor_obj;
    PyObject * string_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &string_obj)) {
        return NULL;
    }
    Tensor* tensor = (Tensor*) PyCapsule_GetPointer(tensor_obj, "Tensor");
    if (tensor == NULL) return NULL;
    //unsigned long goodgrief = 4;
    //Py_ssize_t test_size = PyLong_AsSsize_t(PyLong_FromUnsignedLong(goodgrief));
    //printf("step 0.5\n");
    //PyObject * test_string = PyUnicode_New(test_size, 127);
    //PyErr_Print();
    //printf("step 1\n");
    //if (PyUnicode_Check(string_obj)) {
    //    printf("its definitely a unicode obj\n");
    //} else {
    //    printf("its NOT a unicode obj\n");
    //}

    Py_ssize_t length = PyObject_Length(string_obj);
    PyObject * templen = PyLong_FromSsize_t(length);
    unsigned int nlen = PyLong_AsUnsignedLong(templen);
    char* filepath = (char*) malloc(sizeof(char) * (1 + nlen));
    const char* pyfilepath = PyUnicode_AsUTF8(string_obj);
    for (int i = 0; i < nlen; i++) {
        filepath[i] = pyfilepath[i];
    }
    save_tensor_wrapper(tensor, filepath, nlen);
    free(filepath);
    return Py_BuildValue("");
}

static PyObject * load(PyObject * self, PyObject * args) {
    PyObject * string_obj;
    if (!PyArg_ParseTuple(args, "O", &string_obj)) {
        return NULL;
    }

    Py_ssize_t length = PyObject_Length(string_obj);
    PyObject * templen = PyLong_FromSsize_t(length);
    unsigned int nlen = PyLong_AsUnsignedLong(templen);
    char* filepath = (char*) malloc(sizeof(char) * (nlen));
    const char* pyfilepath = PyUnicode_AsUTF8(string_obj);
    for (int i = 0; i < nlen; i++) {
        filepath[i] = pyfilepath[i];
    }
    Tensor* tensor = load_tensor_wrapper(filepath, nlen);
    free(filepath);
    return PyCapsule_New(tensor, "Tensor", NULL);
}

static PyObject * image(PyObject * self, PyObject * args) {
    PyObject * bytes_obj;
    unsigned int width;
    unsigned int height;
    unsigned int type;
    if (!PyArg_ParseTuple(args, "OIII", &bytes_obj, &width, &height, &type)) {
        return NULL;
    }
    //printf("part 1\n");
    Py_ssize_t length = PyObject_Length(bytes_obj);
    //printf("part 2\n");
    PyObject * templen = PyLong_FromSsize_t(length);
    //printf("part 3\n");
    unsigned int nlen = PyLong_AsUnsignedLong(templen);
    //printf("part 4\n");
    char* bytes = (char*) malloc(sizeof(char) * (nlen));
    //printf("part 5\n");
    const char* pybytes = PyBytes_AsString(bytes_obj);
    //printf("part 6\n");
    for (int i = 0; i < nlen; i++) {
        bytes[i] = pybytes[i];
        //printf("lets see how long this takes... %d\n", i);
    }
    //printf("part 7\n");
    //printf("nlen going into this is...%u\n", nlen);
    Tensor* tensor = load_image_tensor_wrapper(nlen, width, height, type, bytes);
    //printf("part 8\n");
    free(bytes);
    //printf("part 9\n");
    return PyCapsule_New(tensor, "Tensor", NULL);
}


static PyMethodDef tps_methods[] = {
    {"create", create, METH_VARARGS, "Creates a tensor"},
    {"destroy", destroy, METH_VARARGS, "Destroys a tensor"},
    {"size", size, METH_VARARGS, "Gets a tensors size"},
    {"copy", copy, METH_VARARGS, "Copies a tensor by reference"},
    {"clone_t", clone_t, METH_VARARGS, "Copies a tensor by value"},
    {"create_ct", create_ct, METH_VARARGS, "Creates a cpu tensor"},
    {"destroy_ct", destroy_ct, METH_VARARGS, "Destroys a cpu tensor"},
    {"zeros", zeros, METH_VARARGS, "Creates a tensor of zeros"},
    {"ones", ones, METH_VARARGS, "Creates a tensor of ones"},
    {"print", printtn, METH_VARARGS, "Prints the tensor"},
    {"fill", fill, METH_VARARGS, "Fills the tensor with a value"},
    {"set", set, METH_VARARGS, "Sets an element of a tensor to a value"},
    {"get", get, METH_VARARGS, "Gets the value at an index"},
    {"add", add, METH_VARARGS, "Adds two tensors"},
    {"sub", sub, METH_VARARGS, "Subtracts two tensors"},
    {"mul", mul, METH_VARARGS, "Multiplies two tensors"},
    {"div", div, METH_VARARGS, "Divides two tensors"},
    {"add_scalar", add_scalar, METH_VARARGS, "Adds a scalar to a tensor"},
    {"sub_scalar", sub_scalar, METH_VARARGS, "Subtracts a scalar from a tensor"},
    {"mul_scalar", mul_scalar, METH_VARARGS, "Multiplies a tensor by a scalar"},
    {"div_scalar", div_scalar, METH_VARARGS, "Divides a tensor by a scalar"},
    {"transpose", transpose, METH_VARARGS, "Transposes a tensor"},
    //{"sum", sum, METH_VARARGS, "Computes the sum of a tensor"},
    //{"max", max, METH_VARARGS, "Finds the maximum value in a tensor"},
    //{"min", min, METH_VARARGS, "Finds the minimum value in a tensor"},
    {"gradient", gradient, METH_VARARGS, "Computes the gradient of a tensor"},
    {"gate", gate, METH_VARARGS, "Gates a tensor based on a boolean tensor"},
    {"vector_sort", vector_sort, METH_VARARGS, "Sorts a tensor based on a vector tensor"},
    {"vector_add", vector_add, METH_VARARGS, "Adds two tensors based on a vector tensor"},
    {"vector_sub", vector_sub, METH_VARARGS, "Subtracts two tensors based on a vector tensor"},
    {"vector_mul", vector_mul, METH_VARARGS, "Multiplies two tensors based on a vector tensor"},
    {"vector_div", vector_div, METH_VARARGS, "Divides two tensors based on a vector tensor"},
    {"vector_gate", vector_gate, METH_VARARGS, "Gates a tensor based on a boolean vector tensor"},
    {"vector_resize", vector_resize, METH_VARARGS, "Enlarges a tensor and sets its values according to the vector."},
    {"negate", negate, METH_VARARGS, "Returns true for zero values and false for nonzero values"},
    {"enlarge", enlarge, METH_VARARGS, "Enlarges a tensor by a whole number scale factor"},
    {"lesser", lesser, METH_VARARGS, "Returns true if source is less than other"},
    {"greater", greater, METH_VARARGS, "Returns true if source is greater than other"},
    {"lesser_equals", lesser_equals, METH_VARARGS, "Returns true if source is less than or equal to other"},
    {"greater_equals", greater_equals, METH_VARARGS, "Returns true if source is greater than or equal to other"},
    {"equals", equals, METH_VARARGS, "Returns true if source is equal to other"},
    {"randomize", randomize, METH_VARARGS, "Randomizes the tensor's values between two bounds"},
    {"rand_range", rand_range, METH_VARARGS, "Randomizes a tensor's values from 0 to it's size - 1, uniquely"},
    {"save", save, METH_VARARGS, "Saves a tensor to a .tpss file at a given location"},
    {"load", load, METH_VARARGS, "Loads a tensor from a .tpss file at a given location"},
    {"image", image, METH_VARARGS, "Loads an image from a Python bytes object into a tensor of the same size"},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef tps = {
    PyModuleDef_HEAD_INIT,
    "tps",
    PyDoc_STR("A module for tensor operations"),
    -1,
    tps_methods
};

PyMODINIT_FUNC PyInit_tps(void) {
    return PyModule_Create(&tps);
}
