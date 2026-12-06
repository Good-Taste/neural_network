#ifndef NETTOOL
#define NETTOOL

#include <math.h>
#include "matrix.h"

/*====================================函数指针====================================*/

typedef matrix* (*activation_function)(matrix* mp);
typedef matrix* (*dactivation)(matrix* mp);
typedef matrix* (*dloss)(matrix* y_pred, matrix* y_true);

/*====================================层====================================*/

typedef struct
{
    unsigned int in_nv; // 本层输入参数的个数
    unsigned int out_nv; // 本层输出参数的个数

    matrix* z0; // 上层输出结果
    matrix* w; // 权重
    matrix* b; // 偏置
    matrix* a; // 计算结果
    matrix* z1; // 本层输出结果

    matrix* wgrad; // 权重的梯度
    matrix* bgrad; // 偏置的梯度

    matrix* delta;
}layer;

/*====================================激活函数====================================*/

// 激活函数sigmoid
matrix* sigmoid(matrix* mp);
// 激活函数阶跃
matrix* step(matrix* mp);
// relu函数
matrix* relu(matrix* mp);
// 不变输出
matrix* unchanged(matrix* mp);

/*====================================激活函数导数====================================*/

// sigmoid导数
matrix* dsigmoid(matrix* mp);
// relu导数
matrix* drelu(matrix* mp);
// unchanged的导数
matrix* dunchanged(matrix* mp);

/*====================================损失函数====================================*/

// mse
double mse(matrix* y_pred, matrix* y_true);
// mse的导数
matrix* dmse(matrix* y_pred, matrix* y_true);

/*====================================隐藏层函数====================================*/

// 创建层
layer* create_layer(unsigned int inn, unsigned int outn);
// 销毁层
void destroy_layer(layer* l);

/*====================================学习函数====================================*/

// 向前传播
void forward(layer* lay, matrix* in_value, activation_function);
// 反向传播
void backward(layer* lay, matrix* updelta, matrix* upw,
    matrix* y_pred, matrix* y_ture, dactivation dact, dloss dl);
// 参数更新
void updata_para(layer* lay, double lr);

#endif