// math_operations.c
#include <stdio.h>
#include <math.h>

typedef struct {
    int x;
    int y;
} Point;

// Function to add two points
Point add_points(Point p1, Point p2) {
    Point result;
    result.x = p1.x + p2.x;
    result.y = p1.y + p2.y;
    return result;
}

// Function to calculate distance between two points
double distance(Point p1, Point p2) {
    int dx = p1.x - p2.x;
    int dy = p1.y - p2.y;
    return sqrt(dx*dx + dy*dy);
}

// Function to print a point
void print_point(Point p) {
    printf("Point(%d, %d)\n", p.x, p.y);
}
