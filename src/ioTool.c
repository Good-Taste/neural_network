#include "ioTool.h"

dataset* load_data(const char* fname, int numf, int numo)
{
    FILE *fp = fopen(fname, "r");
    if(!fp)
    {
        puts("(load_data)fail to open file.");
        return NULL;
    }

    int count = 0;
    char line[1024];
    while(fgets(line, sizeof(line), fp))
    {
        if(line[0] >= '0' && line[0] <= '9' || line[0] == '-' || line[0] == '.')
            count++; // 统计数据的行数
    }
    rewind(fp); // 使文件指针指向文件开头
    fgets(line, sizeof(line), fp); // 跳过表头

    dataset* data = (dataset*)malloc(sizeof(dataset));
    data->nfeatures = numf;
    data->noutputs = numo;
    data->nsmples = count;
    data->X = (double**)malloc(count * sizeof(double*));
    data->Y = (double**)malloc(count * sizeof(double*));

    for(int i=0; i<count; i++)
    {
        data->X[i] = (double*)malloc(numf * sizeof(double));
        data->Y[i] = (double*)malloc(numo * sizeof(double));
    }

    int row = 0;
    while (fgets(line, sizeof(line), fp) && row < count) {
        line[strcspn(line, "\n\r")] = '\0';

        char *token = strtok(line, ",");
        int col = 0;

        // 读取特征列（x1...xn）
        while (token && col < numf) {
            data->X[row][col] = atof(token);
            token = strtok(NULL, ",");
            col++;
        }

        // 读取标签列（y1...ym）
        int ycol = 0;
        while (token && ycol < numo) {
            data->Y[row][ycol] = atof(token);
            token = strtok(NULL, ",");
            ycol++;
        }

        row++;
    }

    fclose(fp);
    return data;
}

void destroy_dataset(dataset *data)
{
    if (!data) return;
    for (int i = 0; i < data->nsmples; i++)
    {
        free(data->X[i]);
        free(data->Y[i]);
    }
    free(data->X);
    free(data->Y);
    free(data);
}