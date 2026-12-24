from tensorplus import tps as tp
import pytest
import os
from PIL import Image

#tensor_size = 4
#tensor = tp.create(tensor_size)
#other = tp.create(tensor_size)
#vectors = tp.create(tensor_size)
#result = tp.create(tensor_size)

def test_zeros():
    print("Testing zeros()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    num = -1
    print("Testing get()...")
    num = tp.get(tensor, (1,))
    assert num == 0
    return

def test_zeros_multidim():
    print("Testing zeros() multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 2
    tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    num = -1
    print("Testing get()...")
    num = tp.get(tensor, (1,2,3))
    assert num == 0
    return

def test_ones():
    print("Testing ones()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    num = -1
    num = tp.get(tensor, (0,))
    assert num == 1
    return

def test_ones_multidim():
    print("Testing ones() multidim...")
    tensor_dims = 4
    tensor_domains = (4,5,6,7)
    tensor_type = 3
    tensor = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    num = -1
    num = tp.get(tensor, (0,0,0,0))
    assert num == 1
    return

def test_fill():
    print("Testing fill()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 2)
    num = -1
    num = tp.get(tensor, (0,))
    assert num == 2
    return

def test_add():
    print("Testing add()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    tp.fill(other, 2)
    tp.add(tensor, other, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 3
    return

def test_add_multidim():
    print("Testing add() multidim...")
    tensor_dims = 1
    tensor_domains = (4,5,6)
    tensor_type = 5
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    tp.fill(other, 2)
    tp.add(tensor, other, result)
    num = -1
    num = tp.get(result, (0,1,2))
    assert num == 3
    return

def test_print():
    print("Testing print()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    result_domains = (4,5,6)
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    tp.zeros(other)
    tp.fill(result, 2)
    tp.print(result)
    tp.print(tensor)
    tp.print(other)
    return

def test_size():
    print("Testing size()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    num = -1
    num = tp.size(tensor)
    assert num == 4
    return

def test_set():
    print("Testing set...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    num = 5
    ind = 1
    tp.set(tensor, (ind,), num)
    assert tp.get(tensor, (ind,)) == num
    return

def test_sub():
    print("Testing sub()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 2)
    tp.fill(other, 1)
    tp.sub(tensor, other, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 1
    return

def test_mul():
    print("Testing mul()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 2)
    tp.fill(other, 3)
    tp.mul(tensor, other, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 6
    return

def test_div():
    print("Testing div()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 4)
    tp.fill(other, 2)
    tp.div(tensor, other, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 2
    return

def test_add_scalar():
    print("Testing add_scalar()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 1)
    scalar = 2
    tp.add_scalar(tensor, scalar, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 3
    return

def test_sub_scalar():
    print("Testing sub_scalar()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 2)
    scalar = 1
    tp.sub_scalar(tensor, scalar, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 1
    return

def test_mul_scalar():
    print("Testing mul_scalar()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 2)
    scalar = 3
    tp.mul_scalar(tensor, scalar, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 6
    return

def test_div_scalar():
    print("Testing div_scalar()...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 6)
    scalar = 3
    tp.div_scalar(tensor, scalar, result)
    num = -1
    num = tp.get(result, (0,))
    assert num == 2
    return

def test_transpose():
    print("Testing transpose...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.transpose(tensor, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 3
    assert num2 == 2
    assert num3 == 1
    assert num4 == 0
    return

#def test_sum():
#    print("Skipping sum for now...")
#    return

#def test_max():
#    print("Skipping max...")
#    return
    
#def test_min():
#    print("Skipping min...")
#    return

def test_gradient():
    print("Testing gradient...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    gradient_dimension = 1
    tp.gradient(tensor, gradient_dimension, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    tensor_dims = 3
    tensor_domains = (3, 4, 5)
    tensor2 = tp.create(tensor_domains,  tensor_type)
    result2 = tp.create(tensor_domains,  tensor_type)
    tp.zeros(tensor2)
    gradient_dimension = 2
    tp.set(tensor2, (1,1,1), 1)
    tp.set(tensor2, (1,2,1), 2)
    tp.set(tensor2, (1,3,1), 3)
    tp.gradient(tensor2, gradient_dimension, result2)
    num5 = -1
    num6 = -1
    num5 = tp.get(result, (1,1,1))
    num6 = tp.get(result, (1,2,1))
    #tp.print(result2)
    assert num == 1
    assert num2 == 1
    assert num3 == 1
    assert num4 == -3
    assert num5 == 1
    assert num6 == 1
    return

def test_gate():
    print("Testing gate...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(tensor, 1)
    tp.fill(other, 0)
    tp.set(other, (0,), 1)
    tp.set(other, (1,), 2)
    tp.gate(tensor, other, result)
    num1 = -1
    num2 = -1
    num3 = -1
    num4 = -1
    num1 = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num1 == 1
    assert num2 == 1
    assert num3 == 0
    assert num4 == 0
    return

def test_vector_sort():
    print("Testing vector_sort...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    tp.set(other, (0,), 3)
    tp.set(other, (1,), 2)
    tp.set(other, (2,), 1)
    tp.set(other, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    tp.vector_sort(tensor, other, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 3
    assert num2 == 2
    assert num3 == 1
    assert num4 == 0
    return

def test_vector_add():
    print("Testing vector_add...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    tp.set(other, (0,), 4)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 6)
    tp.set(other, (3,), 7)
    tp.set(vectors, (0,), 1)
    tp.set(vectors, (1,), 2)
    tp.set(vectors, (2,), 3)
    tp.set(vectors, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.vector_add(tensor, other, vectors, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 7
    assert num2 == 5
    assert num3 == 7
    assert num4 == 9
    return

def test_vector_add_multidim():
    print("Testing vector_add multidim...")
    tensor_dims = 1
    tensor_domains = (4,5,6,7)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.ones(tensor)
    tp.zeros(other)
    tp.fill(vectors, 2)
    tp.zeros(result)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.vector_add(tensor, other, vectors, result)
    num = tp.get(result, (2,0,0,0))
    num2 = tp.get(result, (0,0,0,0))
    num3 = tp.get(result, (4,5,6,6))
    assert num == 1
    assert num2 == 0
    assert num3 == 0
    return

def test_vector_sub():
    print("Testing vector_sub...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    tp.set(other, (0,), 4)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 6)
    tp.set(other, (3,), 7)
    tp.set(vectors, (0,), 1)
    tp.set(vectors, (1,), 2)
    tp.set(vectors, (2,), 3)
    tp.set(vectors, (3,), 0)
    num = -2
    num2 = -2
    num3 = -2
    num4 = -2
    tp.vector_sub(tensor, other, vectors, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == -1
    assert num2 == -5
    assert num3 == -5
    assert num4 == -5
    return

def test_vector_mul():
    print("Testing vector_mul...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 0)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 2)
    tp.set(tensor, (3,), 3)
    tp.set(other, (0,), 4)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 6)
    tp.set(other, (3,), 7)
    tp.set(vectors, (0,), 1)
    tp.set(vectors, (1,), 2)
    tp.set(vectors, (2,), 3)
    tp.set(vectors, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.vector_mul(tensor, other, vectors, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 12
    assert num2 == 0
    assert num3 == 6
    assert num4 == 14
    return

def test_vector_div():
    print("Testing vector_div...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 4)
    tp.set(tensor, (1,), 6)
    tp.set(tensor, (2,), 8)
    tp.set(tensor, (3,), 10)
    tp.set(other, (0,), 5)
    tp.set(other, (1,), 2)
    tp.set(other, (2,), 3)
    tp.set(other, (3,), 4)
    tp.set(vectors, (0,), 1)
    tp.set(vectors, (1,), 2)
    tp.set(vectors, (2,), 3)
    tp.set(vectors, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.vector_div(tensor, other, vectors, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 2
    assert num2 == 2
    assert num3 == 2
    assert num4 == 2
    return

def test_vector_gate():
    print("Testing vector_gate...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    vectors = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 1)
    tp.set(tensor, (3,), 1)
    tp.set(other, (0,), 0)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 0)
    tp.set(other, (3,), 1)
    tp.set(vectors, (0,), 1)
    tp.set(vectors, (1,), 2)
    tp.set(vectors, (2,), 3)
    tp.set(vectors, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.vector_gate(tensor, other, vectors, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 1
    assert num2 == 0
    assert num3 == 1
    assert num4 == 0
    return

#def test_vector_resize():
#    print("Skipping vector_resize for now...")
#    tensor_size = 4
#    return

#def test_enlarge():
#    print("Skipping enlarge for now...")
#    return

def test_negate():
    print("Testing negate...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 0)
    tp.set(tensor, (2,), 11)
    tp.set(tensor, (3,), 0)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.negate(tensor, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == -1
    assert num2 == 0
    assert num3 == -11
    assert num4 == 0
    return

def test_lesser():
    print("Testing lesser...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 1)
    tp.set(tensor, (3,), 1)
    tp.set(other, (0,), 0)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 0)
    tp.set(other, (3,), 1)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.lesser(tensor, other, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 0
    assert num2 == 1
    assert num3 == 0
    assert num4 == 0
    return

def test_greater():
    print("Testing greater...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 1)
    tp.set(tensor, (3,), 1)
    tp.set(other, (0,), 0)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 0)
    tp.set(other, (3,), 1)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.greater(tensor, other, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 1
    assert num2 == 0
    assert num3 == 1
    assert num4 == 0
    return

def test_lesser_equals():
    print("Testing lesser_equals...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 1)
    tp.set(tensor, (3,), 1)
    tp.set(other, (0,), 0)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 0)
    tp.set(other, (3,), 1)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.lesser_equals(tensor, other, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 0
    assert num2 == 1
    assert num3 == 0
    assert num4 == 1
    return

def test_greater_equals():
    print("Testing greater_equals...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    other = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.set(tensor, (0,), 1)
    tp.set(tensor, (1,), 1)
    tp.set(tensor, (2,), 1)
    tp.set(tensor, (3,), 1)
    tp.set(other, (0,), 0)
    tp.set(other, (1,), 5)
    tp.set(other, (2,), 0)
    tp.set(other, (3,), 1)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    tp.greater_equals(tensor, other, result)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    assert num == 1
    assert num2 == 0
    assert num3 == 1
    assert num4 == 1
    return

def test_rand():
    print("Testing randomize...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    result2 = tp.create(tensor_domains, tensor_type)
    lower_bound = -500
    upper_bound = 500
    result2 = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(result)
    tp.ones(result2)
    num = -1
    num2 = -1
    num3 = -1
    num4 = -1
    #tp.print(tensor)
    #tp.print(result)
    #tp.print(result2)
    tp.rand(tensor, lower_bound, upper_bound, result)
    tp.rand(tensor, lower_bound, upper_bound, result2)
    num = tp.get(result, (0,))
    num2 = tp.get(result, (1,))
    num3 = tp.get(result, (2,))
    num4 = tp.get(result, (3,))
    num5 = tp.get(result2, (0,))
    num6 = tp.get(result2, (1,))
    num7 = tp.get(result2, (2,))
    num8 = tp.get(result2, (3,))
    assert num != num5
    assert num2 != num6
    assert num3 != num7
    assert num4 != num8
    return

def test_rand_range():
    print("testing rand_range...")
    tensor_dims = 2
    tensor_domains = (4, 5, 6)
    tensor_type = 5
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.fill(result, -1)
    tp.rand_range(result, result)
    for i in range (0, 3):
        for j in range (0 , 4):
            for k in range(0, 6):
                #print(f"test rand_range get {i}, {j}")
                assert tp.get(result, (i, j, k)) < (4 * 5 * 6)
                assert tp.get(result, (i, j, k)) >= 0

def test_save_and_load():
    print("Testing save and load...")
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    filepath2 = os.getcwd() + "testfile2"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,))
    assert num == 0
    return

def test_save_and_load_multidim1():
    print("Testing save and load multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 1
    filepath2 = os.getcwd() + "testfile3"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.set(tensor, (1,1,1), 2)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,0,0))
    assert num == 0
    return

def test_save_and_load_multidim2():
    print("Testing save and load multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 2
    filepath2 = os.getcwd() + "testfile3"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.set(tensor, (1,1,1), 2)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,0,0))
    assert num == 0
    return

def test_save_and_load_multidim3():
    print("Testing save and load multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 3
    filepath2 = os.getcwd() + "testfile3"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.set(tensor, (1,1,1), 2)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,0,0))
    assert num == 0
    return

def test_save_and_load_multidim4():
    print("Testing save and load multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 4
    filepath2 = os.getcwd() + "testfile3"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.set(tensor, (1,1,1), 2)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,0,0))
    assert num == 0
    return

def test_save_and_load_multidim5():
    print("Testing save and load multidim...")
    tensor_dims = 3
    tensor_domains = (4,5,6)
    tensor_type = 5
    filepath2 = os.getcwd() + "testfile3"
    tensor = tp.create(tensor_domains, tensor_type)
    test_tensor = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.ones(test_tensor)
    tp.set(tensor, (1,1,1), 2)
    tp.save(tensor, filepath2)
    test_tensor = tp.load(filepath2)
    num = -1
    num = tp.get(test_tensor, (0,0,0))
    assert num == 0
    return

def test_image():
    print("Testing image loading...")
    img = Image.open("testimg.png")
    width, height = img.size
    img = img.convert("RGB", colors=256)
    pixels = img.tobytes()
    tensor_type = 1
    tensor = tp.image(pixels, width, height, tensor_type)
    num = -1
    num = tp.get(tensor, (1, 1))
    assert num < 65535
    assert num > -1
    return


#tp.destroy(tensor)
#tp.destroy(other)
#tp.destroy(vectors)
#tp.destroy(result)
