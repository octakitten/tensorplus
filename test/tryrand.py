from tensorplus import _tps as tp

def main():
    tensor = tp.create((2000,), 1)
    upper = 5
    lower = -5
    result = tp.create((2000,), 1)
    tp.zeros(tensor)
    tp.zeros(result)
    tp.print(tensor)
    print(lower)
    print(upper)
    tp.print(result)
    tp.randomize(tensor, lower, upper, result)
    return

if __name__ == "__main__":
    main()
