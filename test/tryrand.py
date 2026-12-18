from tensorplus import tps as tp

def main():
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
    print(str(num))
    print(str(num2))
    print(str(num3))
    print(str(num4))
    tp.print(result)
    print("-----")
    print(str(num5))
    print(str(num6))
    print(str(num7))
    print(str(num8))
    tp.print(result2)
    return

    return

if __name__ == "__main__":
    main()
