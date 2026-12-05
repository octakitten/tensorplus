from tensorplus import _tps as tp

def main():
    tensor_dims = 1
    tensor_domains = (4,)
    tensor_type = 1
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    tp.zeros(tensor)
    tp.zeros(result)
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
    print(num)
    print(num2)
    print(num3)
    print(num4)
    return

if __name__ == "__main__":
    main()
