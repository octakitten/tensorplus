from tensorplus import tps as tp

def main():
    print("testing rand_range...")
    tensor_dims = 2
    tensor_domains = (4, 5)
    tensor_type = 1
    print("part 1")
    tensor = tp.create(tensor_domains, tensor_type)
    result = tp.create(tensor_domains, tensor_type)
    print("part 2")
    tp.fill(result, -1)
    print("part 3")
    tp.rand_range(result, result)
    print("part 4")
    for i in range (0, 3):
        for j in range (0 , 4):
            print(f"test rand_range get {i}, {j}")
            print(f" {tp.get(result, (i, j))}") 
            print(f" {tp.get(result, (i, j))}")
    return

if __name__ == "__main__":
    main()
