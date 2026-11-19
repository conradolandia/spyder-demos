# spyder_test.py - Simple test in Spyder
import ctypes
from ctypes import Structure, c_int

class Point(Structure):
    _fields_ = [('x', c_int), ('y', c_int)]

# Load your compiled library
lib = ctypes.CDLL('./libmath_ops.so')

lib.add_points.argtypes = [Point, Point]
lib.add_points.restype = Point

# Test
p1 = Point(3, 4)
p2 = Point(7, 1)
result = lib.add_points(p1, p2)
print(f"Result: ({result.x}, {result.y})")
