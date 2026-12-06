#ifndef IOTOOL_H
#define IOTOOL_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    double **X; // 特征
    double **Y; // 标签
    int nsmples; // 样本数
    int nfeatures; // 特征数
    int noutputs; // 输出数
}dataset;

// 读取全部数据
dataset* load_data(const char* fname, int numf, int numo);
// 释放数据集内存空间
void destroy_dataset(dataset *data);

#endif