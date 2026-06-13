from nums import is_prime, factorial
from strutil import slugify


def summary(name, n):
    tag = slugify(name)
    return tag + ":" + str(factorial(n)) + ":" + str(is_prime(n))
