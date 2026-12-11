from . import tps as _tp

'''
Create a tensor.

:Parameters:
domains (tuple): tuple of integers that describe the shape of the tensor
datatype (int): integer that describes what datatype to populate the tensor with

:Returns:
Tensor

:Comments:
Create a tensor with the dimensions described as a tuple.
You can choose the datatype with an integer or a macro that resolves to the integer.
TPS_SHORT would be 1 which populates the tensor with short int numbers
TPS_INT = 2 = integers
TPS_FLOAT = 3 = floats
TPS_DOUBLE = 4 = doubles
TPS_LONG = 5 = longs
'''

def create(domains, datatype):
    return _tp.create(domains, datatype)

'''
Destroy a tensor.

:Parameters:
tensor (Tensor): the tensor you want to release the memory of

:Returns:
none
'''

def destroy(tensor):
    _tp.destroy(tensor)
    return

'''
Get the number of elements of a tensor.
:Parameters:
tensor (Tensor): the tensor you want to find the size of
size (int): the size is put here instead of as a return value

:Returns:
none
'''

def size(tensor, size):
    _tp.size(tensor, size)
    return
    
'''
Create a tensor cpu tensor.

:Parameters:
domains (tuple): tuple of integers that describe the shape of the tensor
datatype (int): integer that describes what datatype to populate the tensor with

:Returns:
Tensor

:Comments:
Create a tensor with the dimensions described as a tuple.

You can choose the datatype with an integer or a macro that resolves to the integer.
This tensor will store its data in system memory instead of device memory.
TPS_SHORT would be 1 which populates the tensor with short int numbers
TPS_INT = 2 = integers
TPS_FLOAT = 3 = floats
TPS_DOUBLE = 4 = doubles
TPS_LONG = 5 = longs
'''

def create_ct(domains, datatype):
    return _tp.create_ct(domains, datatype)

'''
Destroy a cpu tensor.

:Parameters:
tensor (Tensor): the tensor you want to release the memory of

:Returns:
none
'''

def destroy_ct(tensor):
    _tp.destroy_ct(tensor)
    return

'''
Set a specific value to something in a tensor.

:Pararmeters:
tensor (Tensor): the tensor to set a value in
index (tuple): a tuple of ints describing the position of the element you want to change
value (int or double): the value you want to set that specific elemkent to

:Returns:
none

:Comments:
Sets the value at the given index to the value you supply. Only does one value at a time.
'''

def set(tensor, index, value):
    _tp.set(tensor, index, value)
    return
    
'''
Get a value from a tensor.

:Parameters:
tensor (Tensor): tensor you want to get from
index (tuple): tuple of ints that describe the location of the element you want to find

:Returns:
int or double

:Comments:
Gets the value at the given index that you supply. Only gets one value at a time.
Will return either an python integer or double depending on the type of the tensor.
'''

def get(tensor, index):
    return _tp.get(tensor, index)

'''
Copies a tensor into a new variable

:Patameters:
tensor (Tensor): the tensor to be copied
result (any): the variable to be copied into

:Returns:
none

:Comments:
Copies a tensor by value to the new variable.
'''

def copy(tensor, result):
    _tp.copy(tensor, result)
    return

def clone_t(tensor, result):
    _tp.clone_t(tensor, result)
    return

'''
Sets all values of a tensor to 0

:Parameters:
tensor (Tensor): the tensor to set to zero

:Returns:
none
'''

def zeros(tensor):
    _tp.zeros(tensor)
    return
    
'''
Sets all values of a tensor to 1

:Parameters:
tensor (Tensor): the tensor to set to one

:Returns:
none
'''

def ones(tensor):
    _tp.ones(tensor)
    return
    
'''
Sets all values of a tensor to a specific value

:Parameters:
tensor (Tensor): the tensor to set
value (int or double): the value to set the tensor to

:Returns:
none
'''

def fill(tensor, value):
    _tp.fill(tensor, value)
    return
    
'''
Add two tensors together element-wise

:Parameters:
tensor (Tensor): one tensor to add together
other (Tensor): the other tensor to add together
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Adds two tensors together element by element.
The two tensors must be the same size, although they can have different dimensionalities.
'''

def add(tensor, other, result):
    _tp.add(tensor, other, result)
    return
    
'''
Subtract two tensors element-wise

:Parameters:
tensor (Tensor): one tensor to subtract with
other (Tensor): the other tensor to subtract with
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Subtracts two tensors element by element.
The two tensors must be the same size, although they can have different dimensionalities.
'''

def sub(tensor, other, result):
    _tp.sub(tensor, other, result)
    return
    
'''
Multiplies two tensors element-wise

:Parameters:
tensor (Tensor): one tensor to multiply
other (Tensor): the other tensor to multiply
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Multiplies two tensors element by element.
The two tensors must be the same size, although they can have different dimensionalities.
'''

def mul(tensor, other, result):
    _tp.mul(tensor, other, result)
    return
    
'''
Divides two tensors element-wise

:Parameters:
tensor (Tensor): one tensor to divide
other (Tensor): the other tensor to divide
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Divides two tensors element by element.
The two tensors must be the same size, although they can have different dimensionalities.
'''

def div(tensor, other, result):
    _tp.div(tensor, other, result)
    return

'''
Adds a scalar to each element of a tensor

:Parameters:
tensor (Tensor): the tensor to add to
scalar (int or double): the scalar to add in
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Adds a scalar to a tensor.
'''

def add_scalar(tensor, scalar, result):
    _tp.add_scalar(tensor, scalar, result)
    return
    
'''
Subtracts a scalar from each element of a tensor

:Parameters:
tensor (Tensor): the tensor to subtract from
scalar (int or double): the scalar to subtract
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Subtracts a scalar from a tensor.
'''

def sub_scalar(tensor, scalar, result):
    _tp.sub_scalar(tensor, scalar, result)
    return
    
'''
Multiplies a scalar by each element of a tensor

:Parameters:
tensor (Tensor): the tensor to multiply with
scalar (int or double): the scalar to multiply with
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Multiplies a scalar with a tensor.
'''

def mul_scalar(tensor, scalar, result):
    _tp.mul_scalar(tensor, scalar, result)
    return

'''
Divides each element of a tensor by a scalar

:Parameters:
tensor (Tensor): the tensor to be divided
scalar (int or double): the scalar to divide with
result (Tensor): where the result of the operation is stored

:Returns:
none

:Comments:
Divides a tensor by a scalar element-wise.
The tensor's values are the numerator
and the scalar is the denomenator of the division operation.
'''

def div_scalar(tensor, scalar, result):
    _tp.div_scalar(tensor, scalar, result)
    return
    
'''
Transposes a tensor

:Parameters:
tensor (Tensor): the tensor to be transposed
result (Tensor): where the result of the operation is stored

:Returns:
none
'''
def transpose(tensor, result):
    _tp.transpose(tensor, result)
    return

#def sum(tensor):
#    return _tp.sum(tensor)

#def max(tensor, result):
#    return _tp.max(tensor)
    
#def min(tensor, result):
#    return _tp.min(tensor)
    
'''
Takes the difference between elements of a tensor

:Parameters:
tensor (Tensor): the tensor to find the gradient of
result: (Tensor): where the result is stored

:Returns:
none

:Comments:
This is a simple numerical gradient.
It takes the difference between each element and its next neighbor in the tensor and stores that as the value in the result tensor.
The final value of the tensor is measured against the first.
'''

def gradient(tensor, result):
    _tp.gradient(tensor, result)
    return

'''
Only accept some values of a tensor through a gate

:Parameters:
tensor (Tensor): tensor to get values from
booleans (Tensor): boolean tensor that determines which elements get through the gate
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Takes each element of the input tensor and sets its corresponding value in the result tensor either to
    0 if the corresponding value in booleans is false, or 1 if it is true.
'''

def gate(tensor, booleans, result):
    _tp.gate(tensor, booleans, result)
    return

'''
Sorts a tensor by vectors

:Parameters:
tensor (Tensor): tensor to be sorted
vectors (Tensor): integer indices of where to send each invput tensor value to in the result tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the result tensor that the vectors tensor points to.
    So, for element i in tensors (const a) and element i in vectors (const b), element b in result is set to a.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_sort(tensor, vectors, result):
    _tp.vector_sort(tensor, vectors, result)
    return

'''
Adds a tensor to another by vectors

:Parameters:
tensor (Tensor): tensor to be added
other (Tensor): other tensor to be added
vectors (Tensor): integer indices of where to send each invput tensor value to in the other tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the other tensor that the vectors tensor points to.
    It is then added to that value and stored in the results vector.
    So, for element i in tensors (const a), element i in vectors (const b), and element b in other (const c) element b in result is set to a + c.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_add(tensor, other, vectors, result):
    _tp.vector_add(tensor, other, vectors, result)
    return

'''
Subtracts a tensor from another by vectors

:Parameters:
tensor (Tensor): tensor to be subtracted
other (Tensor): other tensor to be subtracted
vectors (Tensor): integer indices of where to send each invput tensor value to in the other tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the other tensor that the vectors tensor points to.
    Then the value in other is subtracted from the value in input and stored in the results vector.
    So, for element i in tensors (const a), element i in vectors (const b), and element b in other (const c) element b in result is set to a - c.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_sub(tensor, other, vectors, result):
    _tp.vector_sub(tensor, other, vectors, result)
    return

'''
Multiplies a tensor by another by vectors

:Parameters:
tensor (Tensor): tensor to be multiplied
other (Tensor): other tensor to be multiplied
vectors (Tensor): integer indices of where to send each invput tensor value to in the other tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the other tensor that the vectors tensor points to.
    Then the value in other is multiplied by the value in input and stored in the results vector.
    So, for element i in tensors (const a), element i in vectors (const b), and element b in other (const c) element b in result is set to a * c.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_mul(tensor, other, vectors, result):
    _tp.vector_mul(tensor, other, vectors, result)
    return

'''
Divides a tensor by another by vectors

:Parameters:
tensor (Tensor): tensor to be divided
other (Tensor): other tensor to divide with
vectors (Tensor): integer indices of where to send each invput tensor value to in the other tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the other tensor that the vectors tensor points to.
    Then the elements in input are divided by those elements of other and stored in the results vector.
    So, for element i in tensors (const a), element i in vectors (const b), and element b in other (const c) element b in result is set to a / c.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_div(tensor, other, vectors, result):
    _tp.vector_div(tensor, other, vectors, result)
    return

'''
Gates a tensor with another by vectors

:Parameters:
tensor (Tensor): tensor to be gated
other (Tensor): other tensor of booleans to gate with
vectors (Tensor): integer indices of where to send each invput tensor value to in the other tensor
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element of the input tensor is sent to the element in the other tensor that the vectors tensor points to.
    Then the elements in input are either set to 0 if the element in other is false, or left alone if the value in other is true, and stored in the results vector.
    So, for element i in tensors (const a), element i in vectors (const b), and element b in other (const c) element b in result is set to a if c >= 1, and 0 if c = 0.
    You will need to ensure that values within the vectors tensor are constained within the size of the results vector,
    or the operation will fail.
'''

def vector_gate(tensor, booleans, vectors, result):
    _tp.vector_gate(tensor, booleans, vectors, result)
    return

'''
Documentation forthcoming later
'''
def vector_resize(tensor, vectors, result):
    _tp.vector_resize(tensor, vectors, result)
    return

'''
Documentation forthcoming later
'''
def enlarge(tensor, scale_factor, result):
    _tp.enlarge(tensor, scale_factor, result)
    return


'''
Takes the logical negation of a tensor

:Parameters:
tensor (Tensor): tensor to be negated
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    Each element in result is set to 0 if the corresponding elemenmt in tensor is non-zero, and 1 if the corresponding element in tensor is 0.
'''

def negate(tensor, result):
    _tp.negate(tensor, result)
    return

'''
Takes the logical less than of a tensor and another

:Parameters:
tensor (Tensor): tensor to be compared
other (Tensor): other tensor to be compared
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    For each element i in tensor (const a) and each element i in other (const b), element i in result is set to 1 if a < b, or 0 if a >= b.
'''
def lesser(tensor, other, result):
    _tp.lesser(tensor, other, result)
    return

'''
Takes the logical greater than of a tensor and another

:Parameters:
tensor (Tensor): tensor to be compared
other (Tensor): other tensor to be compared
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    For each element i in tensor (const a) and each element i in other (const b), element i in result is set to 1 if a > b, or 0 if a <= b.
'''

def greater(tensor, other, result):
    _tp.greater(tensor, other, result)
    return

'''
Takes the logical lesser equals of a tensor and another

:Parameters:
tensor (Tensor): tensor to be compared
other (Tensor): other tensor to be compared
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    For each element i in tensor (const a) and each element i in other (const b), element i in result is set to 1 if a <= b, or 0 if a > b.
'''

def lesser_equals(tensor, other, result):
    _tp.lesser_equals(tensor, other, result)
    return

'''
Takes the logical greater equals of a tensor and another

:Parameters:
tensor (Tensor): tensor to be compared
other (Tensor): other tensor to be compared
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    For each element i in tensor (const a) and each element i in other (const b), element i in result is set to 1 if a >= b, or 0 if a < b.
'''

def greater_equals(tensor, other, result):
    _tp.greater_equals(tensor, other, result)
    return

'''
Takes the logical equals of a tensor and another

:Parameters:
tensor (Tensor): tensor to be compared
other (Tensor): other tensor to be compared
result (Tensor): result of the operation stored here

:Returns:
none

:Comments:
    For each element i in tensor (const a) and each element i in other (const b), element i in result is set to 1 if a == b, or 0 if a != b.
'''

def equals(tensor, other, result):
    _tp.equals(tensor, other, result)
    return

'''
Randomizes the values of a tensor to between an upper and lower bound

:Parameters:
    tensor (Tensor): tensor to be randomized
    lower_bound (int or double): lower bound for the tensor's values
    upper_bound (int or double): upper bound for the tensor's values
    result (Tensor): where the resulting tensor is stored

:Returns:
    none
'''

def randomize(tensor, lower_bound, upper_bound, result):
    _tp.randomize(tensor, lower_bound, upper_bound, result)
    return

'''
Saves a tensor to disk

:Parameters:
    tensor (Tensor): the tensor to save
    path (string): full filepath where you want to save the tensor

:Returns:
    none

:Comments:
    Currently does not work when saving with a file extension. Just name your file without a file extension at the end and it will work. Will fix later.
'''
def save(tensor, path):
    _tp.randomize(tensor, path)
    return

'''
Loads a tensor from disk

:Parameters:
    path (string): full filepath where you want to load the tensor from

:Returns:
    Tensor

:Comments:
    Currently does not work when loading with a file extension. Just name your file without a file extension at the end and it will work. Will fix later.
'''

def load(path):
    return _tp.load(path)

'''
Creates a tensor that represents a PIL image

:Parameters:
    image (Python bytes object): an image formatted by Pillow into a python bytes object
    width (int): width of the image
    height (int): height of the image
    datatype (int): datatype of which to save the image's values as in the resulting tensor

:Returns:
    Tensor

:Comments:
    You'll need to use Pillow to create open or create an image file to then load into this function.
    It will create a tensor that stores the values you provided to it with the image object.
    This means that you'll usually end up storing 3 or 4 individual color values in the tensor for each pixel in the input image.
'''

def image(image, width, height, datatype):
    return _tp.image(image, width, height, datatype)
