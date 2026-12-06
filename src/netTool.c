#include "netTool.h"

/*====================================激活函数====================================*/

// 1 / (1 + e^(-x))
matrix* sigmoid(matrix* mp)
{
    if(!mp)
    {
        puts("(sigmoid)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    for(int i=0; i<mp->row * mp->col; i++)
        mr->data[i] = 1 / (1 + exp(-1 * mp->data[i]));

    return mr;
}

// 1(x > 0), 0(else)
matrix* step(matrix* mp)
{
    if(!mp)
    {
        puts("(step)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    for(int i=0; i<mp->row * mp->col; i++)
    {
        if(mp->data[i] > 0)
            mr->data[i] = 1;
        else
            mr->data[i] = 0;
    }

    return mr;
}

// x(x > 0), 0(else)
matrix* relu(matrix* mp)
{
    if(!mp)
    {
        puts("(relu)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    for(int i=0; i<mp->row * mp->col; i++)
    {
        if(mp->data[i] > 0)
            mr->data[i] = mp->data[i];
        else
            mr->data[i] = 0;
    }

    return mr;
}

// 原型输出
matrix* unchanged(matrix* mp)
{
    if (!mp)
    {
        puts("(unchanged)matrix is NULL.");
        return NULL;
    }

    return copy_mat(mp);
}

/*====================================激活函数的导数====================================*/

matrix* dsigmoid(matrix* mp)
{
    if(!mp)
    {
        puts("(bsigmoid)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    double temp;
    for(int i=0; i<mp->row * mp->col; i++)
    {
        temp = exp(-mp->data[i]);
        mr->data[i] = temp / ((1 + temp) * (1 + temp));
    }

    return mr;
}

matrix* drelu(matrix* mp)
{
    if(!mp)
    {
        puts("(drelu)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    for(int i=0; i<mp->row * mp->col; i++)
    {
        if(mp->data[i] > 0)
            mr->data[i] = 1;
        else
            mr->data[i] = 0;
    }

    return mr;
}

matrix* dunchanged(matrix* mp)
{
    if(!mp)
    {
        puts("(dunchanged)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    full_mat(mr, 1);

    return mr;
}

/*====================================损失函数====================================*/

// mse
double mse(matrix* y_pred, matrix* y_true)
{
    matrix* diff = sub_mat(y_pred, y_true);
    matrix* squared = elem_multi(diff, diff);
    matrix* s = sum_mat(squared, 'a');
    double sum = s->data[0];

    destroy_mat(&diff);
    destroy_mat(&squared);
    destroy_mat(&s);

    return sum / (y_pred->row * y_pred->col);
}

// mse的导数
matrix* dmse(matrix* y_pred, matrix* y_true)
{
    matrix* diff = sub_mat(y_pred, y_true);
    matrix* mr = const_multi(diff, 2.0 / y_pred->row / y_pred->col);
    destroy_mat(&diff);

    return mr;
}

/*====================================隐藏层函数====================================*/

// 创建隐藏层
layer* create_layer(unsigned int inn, unsigned int outn)
{
    layer* lay = (layer*)malloc(sizeof(layer));

    lay->in_nv = inn;
    lay->out_nv = outn;

    lay->z0 = create_mat(1, inn);
    lay->b = create_mat(1, outn);
    lay->w = create_mat(inn, outn);
    lay->a = NULL;
    lay->z1 = NULL;
    lay->wgrad = NULL;
    lay->bgrad = NULL;
    lay->delta = NULL;

    full_mat(lay->b, 0);
    rand_full_mat(lay->w);

    return lay;
}

// 销毁层
void destroy_layer(layer* l)
{
    if(!l)
    {
        puts("(destroy_layer)layer is NULL.");
        return;
    }

    destroy_mat(&l->a);
    destroy_mat(&l->b);
    destroy_mat(&l->w);
    destroy_mat(&l->z0);
    destroy_mat(&l->z1);
    destroy_mat(&l->wgrad);
    destroy_mat(&l->bgrad);
    destroy_mat(&l->delta);

    free(l);
}

/*====================================学习算法====================================*/

// 向前传播
void forward(layer* lay, matrix* in_value, activation_function activation)
{
    if(!lay || !in_value || !activation)
    {
        puts("(forward)NULL pointer.");
        return;
    }

    if(in_value->row != 1 || in_value->col != lay->in_nv)
    {
        puts("(forward)input shape mismatch.");
        return;
    }

    memcpy(lay->z0->data, in_value->data, lay->in_nv * sizeof(double)); // z0: 1*inn

    matrix* temp = dot_mat(lay->z0, lay->w); // temp: 1*outn
    destroy_mat(&lay->a);
    lay->a = add_mat(temp, lay->b); // a: 1*outn
    destroy_mat(&lay->z1);
    lay->z1 = activation(lay->a); // z1: 1*outn
    destroy_mat(&temp);
}

// 反向传播
void backward(layer* lay, matrix* updelta, matrix* upw,
    matrix* y_pred, matrix* y_ture, dactivation dact, dloss dl)
{
    matrix* dz = dact(lay->a); // a: 1*outn，激活函数的导数
    matrix* dL = NULL;

    if(upw == NULL)
    {
        dL = dl(y_pred, y_ture); // dL: 1*outn
    }
    else
    {
        matrix* wt = transpose_mat(upw); // 上一层的权重
        dL = dot_mat(updelta, wt); // 本层的损失
        destroy_mat(&wt);
    }

    // 释放旧参数结果
    destroy_mat(&lay->delta);
    destroy_mat(&lay->wgrad);
    destroy_mat(&lay->bgrad);

    // 计算新参数结果
    matrix* z0t = transpose_mat(lay->z0); // z0^T: inn*1
    lay->delta = elem_multi(dL, dz); // delta: 1*outn
    lay->wgrad = dot_mat(z0t, lay->delta); // wgrad: inn * outn
    lay->bgrad = copy_mat(lay->delta); // bgrad: 1*outn

    // 清楚临时变量
    destroy_mat(&dL);
    destroy_mat(&dz);
    destroy_mat(&z0t);
}

// 参数更新
void updata_para(layer* lay, double lr)
{
    // 权重更新
    for(unsigned int i=0; i<lay->w->row*lay->w->col; i++)
        lay->w->data[i] -= lr * lay->wgrad->data[i];

    // 偏置更新
    for(unsigned int i=0; i<lay->b->row*lay->b->col; i++)
        lay->b->data[i] -= lr * lay->bgrad->data[i];
}