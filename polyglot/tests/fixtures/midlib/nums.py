def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)
