#include "matrix.h"

matrix* create_mat(unsigned int nrow, unsigned int ncol)
{
    matrix* mat = (matrix*)malloc(sizeof(matrix));
    if(!mat)
    {
        printf("(create_mat)creating matrix is failed.\n");
        return NULL;
    }

    mat->data = (double*)calloc(nrow * ncol, sizeof(double));
    mat->row = nrow;
    mat->col = ncol;
    
    return mat;
}

matrix* add_mat(matrix* mp1, matrix* mp2)
{
    if(mp1->row != mp2->row || mp1->col != mp2->col)
    {
        printf("(add_mat)the shape is not equal.\n");
        return NULL;
    }

    matrix* result = create_mat(mp1->row, mp1->col);
    for(int i=0; i<result->row; i++)
        for(int j=0; j<result->col; j++)
            result->data[i * result->col + j] = 
            mp1->data[i * result->col + j] + mp2->data[i * result->col + j];

    return result;
}

matrix* sub_mat(matrix* mp1, matrix* mp2)
{
    if(mp1->row != mp2->row || mp1->col != mp2->col)
    {
        printf("(sub_mat)the shape is not equal.\n");
        return NULL;
    }

    matrix* result = create_mat(mp1->row, mp1->col);
    for(int i=0; i<result->row; i++)
        for(int j=0; j<result->col; j++)
            result->data[i * result->col + j] = 
            mp1->data[i * result->col + j] - mp2->data[i * result->col + j];

    return result;
}

matrix* dot_mat(matrix* mp1, matrix* mp2)
{
    if(mp1->col != mp2->row)
    {
        printf("(dot_mat)the shape is not true and dot is failed.\n");
        return NULL;
    }

    matrix* result = create_mat(mp1->row, mp2->col);
    for(int i=0; i<mp1->row; i++)
        for(int j=0; j<mp2->col; j++)
            for(int k=0; k<mp1->col; k++)
                result->data[i*result->col+j] += 
                mp1->data[i*mp1->col+k] * mp2->data[j+k*mp2->col];

    return result;
}

matrix* elem_multi(matrix* mp1, matrix* mp2)
{
    if(mp1->row != mp2->row || mp1->col != mp2->col)
    {
        puts("(elem_multi)the shape is not true and dot is failed.");
        return NULL;
    }

    matrix* result = create_mat(mp1->row, mp1->col);
    for(int i=0; i<mp1->row * mp1->col; i++)
        result->data[i] = mp1->data[i] * mp2->data[i];

    return result;
}

matrix* sum_mat(matrix* mp, char mode)
{
    if(!mp)
    {
        puts("(row_sum)matrix is NULL");
        return NULL;
    }

    if(mode == 'r')
    {
        matrix *mr = create_mat(mp->row, 1);
        for(int i=0; i<mp->row; i++)
            for(int j=0; j<mp->col; j++)
                mr->data[i] += mp->data[i*mp->col+j];
        return mr;
    }
    else if(mode == 'c')
    {
        matrix *mr = create_mat(1, mp->col);
        for(int j=0; j<mp->col; j++)
            for(int i=0; i<mp->row; i++)
                mr->data[j] += mp->data[i*mp->col+j];
        return mr;
    }
    else if(mode == 'a')
    {
        matrix *mr = create_mat(1, 1);
        for(int i=0; i<mp->row*mp->col; i++)
            mr->data[0] += mp->data[i];
        return mr;
    }
    else
    {
        puts("(sum_mat)mode is error.");
        return NULL;
    }
}

matrix* const_multi(matrix* mp, double c)
{
    if(!mp)
    {
        puts("(const_multi)matrix is NULL.");
        return NULL;
    }

    matrix* mr = create_mat(mp->row, mp->col);
    for(int i=0; i<mp->row * mp->col; i++)
        mr->data[i] = mp->data[i] * c;

    return mr;
}

matrix* transpose_mat(matrix *mp)
{
    if(!mp)
    {
        puts("(transpose_mat)mp is NULL.");
        return NULL;
    }
    
    unsigned int nr = mp->row;
    unsigned int nc = mp->col;

    matrix* mr = create_mat(nc, nr);

    for(int i=0; i<nc; i++)
        for(int j=0; j<nr; j++)
            mr->data[i*nr+j] = mp->data[i+j*nc];

    return mr;
}

matrix* arr2mat(double* arr, unsigned int nr, unsigned int nc)
{
    matrix* mat = create_mat(nr, nc);

    memcpy(mat->data, arr, nr * nc * sizeof(double));

    return mat;
}

matrix* copy_mat(matrix* mp)
{
    matrix* mr = create_mat(mp->row, mp->col);

    memcpy(mr->data, mp->data, mp->row*mp->col*sizeof(double));

    return mr;
}

void full_mat(matrix* mp, double element)
{
    for(int i=0; i<mp->row; i++)
    {
        for(int j=0; j<mp->col; j++)
            mp->data[i * mp->col + j] = element;
    }
}

void rand_full_mat(matrix* mp)
{
    double limit = sqrt(6.0 / mp->row);

    for(int i=0; i<mp->row; i++)
    {
        for(int j=0; j<mp->col; j++)
            mp->data[i * mp->col + j] = rand_uniform(limit);
    }
}

void show_mat(matrix* mp)
{
    for(int i=0; i<mp->row; i++)
    {
        for(int j=0; j<mp->col; j++)
            printf(" %lf", mp->data[i * mp->col + j]);
        putchar('\n');
    }
    putchar('\n');
}

void destroy_mat(matrix** mp)
{
    if(!mp || !(*mp)) return;
    free((*mp)->data);
    free(*mp);
    *mp = NULL;
}

double rand_uniform(double scale)
{
    return (2.0 * rand() / ((double)RAND_MAX + 1.0) - 1.0) * scale;
}