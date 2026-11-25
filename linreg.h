typedef struct {
    float weight;
    float bias;
    float *features;
    float *targets;
} LinearRegression;

LinearRegression *lr_create(float *features, float* targets);

void lr_destroy(LinearRegression *model);

float mse(LinearRegression *model);
