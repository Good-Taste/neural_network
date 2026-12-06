#include "matrix.h"
#include "netTool.h"
#include "ioTool.h"

int main(void)
{
    // 为随机数做准备
    srand((unsigned int)time(NULL));

    // 数据载入
    char fname[] = "data/train.csv";
    dataset* train_data = load_data(fname, 1, 1);

    // 网络构建
    layer* begin = create_layer(1, 64);
    layer* l1 = create_layer(64, 64);
    layer* l2 = create_layer(64, 32);
    layer* end = create_layer(32, 1);
    matrix* x_train = NULL;
    matrix* y_true = NULL;
    double x_temp;
    double y_temp;

    // 训练
    for(int i=0; i<train_data->nsmples; i++)
    {
        // 输入数据
        x_temp = train_data->X[i][0];
        y_temp = train_data->Y[i][0];
        x_train = arr2mat((double[]){x_temp}, 1, 1);
        y_true = arr2mat((double[]){y_temp}, 1, 1);

        // 向前传播
        forward(begin, x_train, relu);
        forward(l1, begin->z1, relu);
        forward(l2, l1->z1, relu);
        forward(end, l2->z1, unchanged);

        // 反向传播
        backward(end, NULL, NULL, end->z1, y_true, dunchanged, dmse);
        backward(l2, end->delta, end->w, NULL, NULL, drelu, dmse);
        backward(l1, l2->delta, l2->w, NULL, NULL, drelu, dmse);
        backward(begin, l1->delta, l1->w, NULL, NULL, drelu, dmse);

        // 参数更新
        updata_para(begin, 1e-3);
        updata_para(l1, 1e-3);
        updata_para(l2, 1e-3);
        updata_para(end, 1e-3);

        destroy_mat(&x_train);
        destroy_mat(&y_true);
    }

    // 展示
    y_temp = train_data->Y[train_data->nsmples - 1][0];
    y_true = arr2mat((double[]){y_temp}, 1, 1);
    printf("%f\n", mse(end->z1, y_true));

    // 释放内存
    destroy_layer(begin);
    destroy_layer(l1);
    destroy_layer(l2);
    destroy_layer(end);

    destroy_dataset(train_data);

    return 0;
}