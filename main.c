#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <stdint.h>
#include <math.h>
//one transformer layer's weights
typedef struct{
    float* ln1w;
    float* ln1b;
    float* qkvw;
    float* qkvb;
    float* attprojw;
    float* attprojb;
    float* ln2w;
    float* ln2b;
    float* fcw;
    float* fcb;
    float* fcprojw;
    float* fcprojb;
} TransformerLayerWeights;

typedef struct{
    int8_t* ln1w;
    int8_t* ln1b;
    int8_t* qkvw;
    int8_t* qkvb;
    int8_t* attprojw;
    int8_t* attprojb;
    int8_t* ln2w;
    int8_t* ln2b;
    int8_t* fcw;
    int8_t* fcb;
    int8_t* fcprojw;
    int8_t* fcprojb;

    // scaling factors for quantization later
    float scale_ln1w;
    float scale_ln1b;
    float scale_qkvw;
    float scale_qkvb;
    float scale_attprojw;
    float scale_attprojb;
    float scale_ln2w;
    float scale_ln2b;
    float scale_fcw;
    float scale_fcb;
    float scale_fcprojw;
    float scale_fcprojb;

} QuantizedLayer;



typedef struct{
    int num_layers;
    int channels;
    int num_heads;
    int max_seq_len;
    int vocab_size;
} GPT2Config;


TransformerLayerWeights* alloc_layer(GPT2Config config) {
    int C = config.channels;

    TransformerLayerWeights* layer = malloc(sizeof(TransformerLayerWeights));

    layer->ln1w = malloc(C * sizeof(float));
    layer->ln1b = malloc(C * sizeof(float));
    layer->qkvw = malloc(3 * C * C * sizeof(float));
    layer->qkvb = malloc(3 * C * sizeof(float));
    layer->attprojw = malloc(C * C * sizeof(float));
    layer->attprojb = malloc(C * sizeof(float));
    layer->ln2w = malloc(C * sizeof(float));
    layer->ln2b = malloc(C * sizeof(float));
    layer->fcw = malloc(4 * C * C * sizeof(float));
    layer->fcb = malloc(4 * C * sizeof(float));
    layer->fcprojw = malloc(C * 4 * C * sizeof(float));
    layer->fcprojb = malloc(C * sizeof(float));

    return layer;

}

void load_layer_from_file(TransformerLayerWeights* layer, GPT2Config config, FILE* file) {
    int C = config.channels;
    
    fread(layer->ln1w,     sizeof(float), C, file);
    fread(layer->ln1b,     sizeof(float), C, file);
    fread(layer->qkvw,     sizeof(float), 3 * C * C, file);
    fread(layer->qkvb,     sizeof(float), 3 * C, file);
    fread(layer->attprojw, sizeof(float), C * C, file);
    fread(layer->attprojb, sizeof(float), C, file);
    fread(layer->ln2w,     sizeof(float), C, file);
    fread(layer->ln2b,     sizeof(float), C, file);
    fread(layer->fcw,      sizeof(float), 4 * C * C, file);
    fread(layer->fcb,      sizeof(float), 4 * C, file);
    fread(layer->fcprojw,  sizeof(float), 4 * C * C, file);
    fread(layer->fcprojb,  sizeof(float), C, file);
}


void free_layer(TransformerLayerWeights* layer) {
    free(layer->ln1w);
    free(layer->ln1b);
    free(layer->qkvw);
    free(layer->qkvb);
    free(layer->attprojw);
    free(layer->attprojb);
    free(layer->ln2w);
    free(layer->ln2b);
    free(layer->fcw);
    free(layer->fcb);
    free(layer->fcprojw);
    free(layer->fcprojb);
    free(layer);
}

long get_memory_usage_kb() {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss / 1024 /1024; // convert to MB
}


float quantize_array(int8_t* dst, float* src, int n){
    //find max absolute value
    float max_val = 0.0f;
    for (int i = 0; i < n; i++) {
        float abs_val = fabsf(src[i]);
        if (abs_val > max_val) {
            max_val = abs_val;
        }
    }

    // avoid division by zero
    if (max_val == 0.0f){
        max_val = 1.0f;
    }
    
    float scale = max_val / 127.0f; // 127 is max int8 value

    for (int i = 0; i < n; i++) {
        dst[i] = (int8_t)(src[i] / scale);
    }

    return scale;
}

// quantize a full layer from float32 to int8
QuantizedLayer* quantize_layer(TransformerLayerWeights* src, GPT2Config config) {
    int C = config.channels;

    QuantizedLayer* q = malloc(sizeof(QuantizedLayer));

    q->ln1w = malloc(C * sizeof(int8_t));
    q->ln1b = malloc(C * sizeof(int8_t));
    q->qkvw = malloc(3 * C * C * sizeof(int8_t));
    q->qkvb = malloc(3 * C * sizeof(int8_t));
    q->attprojw = malloc(C * C * sizeof(int8_t));
    q->attprojb = malloc(C * sizeof(int8_t));
    q->ln2w = malloc(C * sizeof(int8_t));
    q->ln2b = malloc(C * sizeof(int8_t));
    q->fcw = malloc(4 * C * C * sizeof(int8_t));
    q->fcb = malloc(4 * C * sizeof(int8_t));
    q->fcprojw = malloc(C * 4 * C * sizeof(int8_t));
    q->fcprojb = malloc(C * sizeof(int8_t));    

    // quantize each array and store

    q->scale_ln1w = quantize_array(q->ln1w, src->ln1w, C);
    q->scale_ln1b = quantize_array(q->ln1b, src->ln1b, C);
    q->scale_qkvw = quantize_array(q->qkvw, src->qkvw, 3 * C * C);
    q->scale_qkvb = quantize_array(q->qkvb, src->qkvb, 3 * C);
    q->scale_attprojw = quantize_array(q->attprojw, src->attprojw, C * C);
    q->scale_attprojb = quantize_array(q->attprojb, src->attprojb, C);
    q->scale_ln2w = quantize_array(q->ln2w, src->ln2w, C);
    q->scale_ln2b = quantize_array(q->ln2b, src->ln2b, C);
    q->scale_fcw = quantize_array(q->fcw, src->fcw, 4 * C * C);
    q->scale_fcb = quantize_array(q->fcb, src->fcb, 4 * C);
    q->scale_fcprojw = quantize_array(q->fcprojw, src->fcprojw, C * 4 * C);
    q->scale_fcprojb = quantize_array(q->fcprojb, src->fcprojb, C); 

    return q;

}

// free a quantized layer

void free_quantized_layer(QuantizedLayer*q){
    free(q->ln1w);
    free(q->ln1b);
    free(q->qkvw);
    free(q->qkvb);
    free(q->attprojw);
    free(q->attprojb);
    free(q->ln2w);
    free(q->ln2b);
    free(q->fcw);
    free(q->fcb);
    free(q->fcprojw);
    free(q->fcprojb);
    free(q);
}

// quantized approach function

long quantized_approach(GPT2Config config){
    printf("\n--- QUANTIZED APPROACH (one layer at a time) ---\n");

    FILE* file = fopen("gpt2_weights.bin", "rb");
    if (!file) {
        printf("Error: could not open gpt2_weights.bin\n");
        return 0;   
    }

    long mem_before = get_memory_usage_kb();
    printf("Memory before: %ld MB\n", mem_before);

    for (int i = 0; i < config.num_layers; i++) {

        //load float32 layer
        TransformerLayerWeights* layer = alloc_layer(config);
        load_layer_from_file(layer, config, file);

        // quantize to int8
        QuantizedLayer* qlayer = quantize_layer(layer, config);
        free_layer(layer); // free original float layer immediately

        long current_mem = get_memory_usage_kb();
        printf("Layer %d quantized: %ld MB\n", i+1, current_mem);

        free_quantized_layer(qlayer); // free quantized layer before next iteration
    }

    long mem_after = get_memory_usage_kb();
    printf("Peak memory used: %ld MB\n", mem_after - mem_before);

    fclose(file);
    return mem_after - mem_before;
}




long naive_approach(GPT2Config config) {
    printf("\n--- NAIVE APPROACH (all layers at once) ---\n");
    
    FILE* file = fopen("gpt2_weights.bin", "rb");
    if (!file) {
        printf("Error: could not open gpt2_weights.bin\n");
        return 0;
    }
    
    long mem_before = get_memory_usage_kb();
    printf("Memory before: %ld MB\n", mem_before);
    
    TransformerLayerWeights* layers[12];
    for (int i = 0; i < config.num_layers; i++) {
        layers[i] = alloc_layer(config);
        load_layer_from_file(layers[i], config, file);
    }
    
    long mem_after = get_memory_usage_kb();
    printf("Memory after: %ld MB\n", mem_after);
    printf("Peak memory used: %ld MB\n", mem_after - mem_before);
    
    for (int i = 0; i < config.num_layers; i++) {
        free_layer(layers[i]);
    }
    
    fclose(file);
    printf("All layers freed\n");

    return mem_after - mem_before;
}


long optimized_approach(GPT2Config config) {
    printf("\n--- OPTIMIZED APPROACH (one layer at a time) ---\n");
    
    FILE* file = fopen("gpt2_weights.bin", "rb");
    if (!file) {
        printf("Error: could not open gpt2_weights.bin\n");
        return 0;
    }
    
    long mem_before = get_memory_usage_kb();
    printf("Memory before: %ld MB\n", mem_before);
    
    for (int i = 0; i < config.num_layers; i++) {
        TransformerLayerWeights* layer = alloc_layer(config);
        load_layer_from_file(layer, config, file);
        
        long current_mem = get_memory_usage_kb();
        printf("Layer %d loaded: %ld MB\n", i+1, current_mem);
        
        free_layer(layer);
    }
    
    long mem_after = get_memory_usage_kb();
    printf("Peak memory used: %ld MB\n", mem_after - mem_before);
    
    fclose(file);
    return mem_after - mem_before;
}



int main() { 
    printf("LLM Memory Manager\n");

    GPT2Config config;
    config.num_layers = 12;
    config.channels = 768;
    config.num_heads = 12;
    config.max_seq_len = 1024;
    config.vocab_size = 50257;

    long opt_mem = optimized_approach(config);
    long quant_mem = quantized_approach(config);
    long naive_mem = naive_approach(config);


    // write results to CSV for Python
    FILE* csv = fopen("results.csv", "w");
    fprintf(csv, "approach,peak_memory_mb\n");
    fprintf(csv, "naive,%ld\n", naive_mem);
    fprintf(csv, "optimized,%ld\n", opt_mem);
    fprintf(csv, "quantized,%ld\n", quant_mem);
    fclose(csv);
    printf("\nResults saved to results.csv\n");

    return 0;
}