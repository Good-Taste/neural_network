#ifndef MATRIX_H
#define MATRIX_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

typedef struct
{
    unsigned int row;
    unsigned int col;
    double* data;
}matrix;

// 创建矩阵
matrix* create_mat(unsigned int nrow, unsigned int ncol);
// 矩阵加法
matrix* add_mat(matrix* mp1, matrix* mp2);
// 矩阵减法
matrix* sub_mat(matrix* mp1, matrix* mp2);
// 矩阵乘法
matrix* dot_mat(matrix* mp1, matrix* mp2);
// 数组转矩阵
matrix* arr2mat(double* arr, unsigned int nr, unsigned int nc);
// 矩阵元素逐项乘法
matrix* elem_multi(matrix* mp1, matrix* mp2);
// 矩阵元素求和
matrix* sum_mat(matrix* mp, char mode);
// 常数乘矩阵
matrix* const_multi(matrix* mp, double c);
// 矩阵转置
matrix* transpose_mat(matrix *mp);
// 矩阵复制
matrix* copy_mat(matrix* mp);
// 将矩阵中填充指定元素
void full_mat(matrix* mp, double element);
// 在矩阵中填入随机数
void rand_full_mat(matrix* mp);
// 展示矩阵
void show_mat(matrix* mp);
// 释放矩阵占用内存
void destroy_mat(matrix** mp);

// 生成随机数
double rand_uniform(double scale);

#endif