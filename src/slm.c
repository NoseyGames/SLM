/* SLM -- a byte-level causal transformer, training and inference in C11.
 * No neural-network libraries, pretrained weights, or external runtime.
 * See README.md for architecture, checkpoint format and limitations. */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <time.h>

#define VOCAB 256
#define MAX_LAYERS 8
#define MAX_PARAMS (2 + MAX_LAYERS * 6 + 1)
#define MAX_TAPE 256
#define VERSION 1
#define EPS 1e-5f

static _Noreturn void die(const char *message) { fprintf(stderr, "SLM: %s\n", message); exit(EXIT_FAILURE); }
static void *allocate(size_t n, size_t size) {
    void *p;
    if (size && n > SIZE_MAX / size) die("Allocation size overflow.");
    p = calloc(n ? n : 1, size);
    if (!p) die("Out of memory. Reduce --width, --layers, or --context.");
    return p;
}
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}
static float uniform(uint64_t *state) {
    return (float)((rng_next(state) >> 40) + 0.5) / 16777216.0f;
}
static float normal(uint64_t *state) {
    return sqrtf(-2.0f * logf(uniform(state))) * cosf(6.28318530718f * uniform(state));
}

typedef enum { LEAF, ADD, MATMUL, EMBED, NORM, GELU, ATTENTION, XENT } Op;
typedef struct Tensor {
    int rows, cols, heads;
    float *v, *g, *cache;
    int *ids;
    Op op;
    struct Tensor *a, *b, *c;
} Tensor;
typedef struct { Tensor *nodes[MAX_TAPE]; int count; } Tape;

static size_t count(const Tensor *t) { return (size_t)t->rows * (size_t)t->cols; }
static Tensor *tensor(Tape *tape, int rows, int cols, Op op, Tensor *a, Tensor *b, Tensor *c) {
    Tensor *t = allocate(1, sizeof(*t));
    t->rows = rows; t->cols = cols; t->op = op; t->a = a; t->b = b; t->c = c;
    t->v = allocate(count(t), sizeof(float)); t->g = allocate(count(t), sizeof(float));
    if (tape) {
        if (tape->count == MAX_TAPE) die("Autograd tape capacity exceeded.");
        tape->nodes[tape->count++] = t;
    }
    return t;
}
static void tensor_free(Tensor *t) { free(t->v); free(t->g); free(t->cache); free(t->ids); free(t); }
static void tape_free(Tape *tape) {
    int i; for (i = 0; i < tape->count; ++i) tensor_free(tape->nodes[i]);
    tape->count = 0;
}
static Tensor *add(Tape *tape, Tensor *a, Tensor *b) {
    size_t i; Tensor *t = tensor(tape, a->rows, a->cols, ADD, a, b, NULL);
    if (a->rows != b->rows || a->cols != b->cols) die("Internal add shape mismatch.");
    for (i = 0; i < count(t); ++i) t->v[i] = a->v[i] + b->v[i];
    return t;
}
static Tensor *matmul(Tape *tape, Tensor *a, Tensor *b) {
    int i, k, j; Tensor *t;
    if (a->cols != b->rows) die("Internal matrix shape mismatch.");
    t = tensor(tape, a->rows, b->cols, MATMUL, a, b, NULL);
    for (i = 0; i < a->rows; ++i) for (k = 0; k < a->cols; ++k) {
        float x = a->v[i * a->cols + k];
        for (j = 0; j < b->cols; ++j) t->v[i * b->cols + j] += x * b->v[k * b->cols + j];
    }
    return t;
}
static Tensor *embed(Tape *tape, Tensor *table, const int *ids, int length) {
    int i; Tensor *t = tensor(tape, length, table->cols, EMBED, table, NULL, NULL);
    t->ids = allocate((size_t)length, sizeof(int));
    for (i = 0; i < length; ++i) {
        if (ids[i] < 0 || ids[i] >= table->rows) die("Embedding token out of range.");
        t->ids[i] = ids[i];
        memcpy(t->v + i * t->cols, table->v + ids[i] * t->cols, (size_t)t->cols * sizeof(float));
    }
    return t;
}
static Tensor *rmsnorm(Tape *tape, Tensor *a) {
    int i, j; Tensor *t = tensor(tape, a->rows, a->cols, NORM, a, NULL, NULL);
    t->cache = allocate((size_t)a->rows, sizeof(float));
    for (i = 0; i < a->rows; ++i) {
        double sum = 0;
        for (j = 0; j < a->cols; ++j) { float x = a->v[i * a->cols + j]; sum += (double)x * x; }
        t->cache[i] = 1.0f / sqrtf((float)(sum / a->cols) + EPS);
        for (j = 0; j < a->cols; ++j) t->v[i * a->cols + j] = a->v[i * a->cols + j] * t->cache[i];
    }
    return t;
}
static Tensor *gelu(Tape *tape, Tensor *a) {
    size_t i; Tensor *t = tensor(tape, a->rows, a->cols, GELU, a, NULL, NULL);
    for (i = 0; i < count(t); ++i) {
        float x = a->v[i];
        t->v[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
    return t;
}
static Tensor *attention(Tape *tape, Tensor *q, Tensor *k, Tensor *v, int heads) {
    int h, i, j, d, n = q->rows, width = q->cols, hd = width / heads;
    float scale = 1.0f / sqrtf((float)hd);
    Tensor *t = tensor(tape, n, width, ATTENTION, q, k, v);
    t->heads = heads;
    t->cache = allocate((size_t)heads * (size_t)n * (size_t)n, sizeof(float));
    for (h = 0; h < heads; ++h) for (i = 0; i < n; ++i) {
        float *p = t->cache + ((size_t)h * n + i) * n, maximum = -FLT_MAX;
        double sum = 0;
        for (j = 0; j <= i; ++j) {
            float dot = 0;
            for (d = 0; d < hd; ++d) dot += q->v[i * width + h * hd + d] * k->v[j * width + h * hd + d];
            p[j] = dot * scale; if (p[j] > maximum) maximum = p[j];
        }
        for (j = 0; j <= i; ++j) { p[j] = expf(p[j] - maximum); sum += p[j]; }
        for (j = 0; j <= i; ++j) {
            p[j] /= (float)sum;
            for (d = 0; d < hd; ++d) t->v[i * width + h * hd + d] += p[j] * v->v[j * width + h * hd + d];
        }
    }
    return t;
}
static Tensor *cross_entropy(Tape *tape, Tensor *logits, const int *targets) {
    int i, j; double loss = 0;
    Tensor *t = tensor(tape, 1, 1, XENT, logits, NULL, NULL);
    t->ids = allocate((size_t)logits->rows, sizeof(int));
    t->cache = allocate(count(logits), sizeof(float));
    for (i = 0; i < logits->rows; ++i) {
        float maximum = -FLT_MAX; double sum = 0;
        if (targets[i] < 0 || targets[i] >= logits->cols) die("Target byte out of range.");
        t->ids[i] = targets[i];
        for (j = 0; j < logits->cols; ++j) if (logits->v[i * logits->cols + j] > maximum) maximum = logits->v[i * logits->cols + j];
        for (j = 0; j < logits->cols; ++j) {
            float p = expf(logits->v[i * logits->cols + j] - maximum);
            t->cache[i * logits->cols + j] = p; sum += p;
        }
        loss += log(sum) + maximum - logits->v[i * logits->cols + targets[i]];
        for (j = 0; j < logits->cols; ++j) t->cache[i * logits->cols + j] /= (float)sum;
    }
    t->v[0] = (float)(loss / logits->rows);
    return t;
}
static void backward(Tape *tape, Tensor *loss, float loss_scale) {
    int node; loss->g[0] = loss_scale;
    for (node = tape->count - 1; node >= 0; --node) {
        Tensor *t = tape->nodes[node], *a = t->a, *b = t->b;
        size_t z; int i, j, k;
        switch (t->op) {
        case ADD:
            for (z = 0; z < count(t); ++z) { a->g[z] += t->g[z]; b->g[z] += t->g[z]; }
            break;
        case MATMUL:
            for (i = 0; i < a->rows; ++i) for (k = 0; k < a->cols; ++k) {
                float dx = 0, x = a->v[i * a->cols + k];
                for (j = 0; j < b->cols; ++j) {
                    float dy = t->g[i * b->cols + j];
                    dx += dy * b->v[k * b->cols + j];
                    b->g[k * b->cols + j] += x * dy;
                }
                a->g[i * a->cols + k] += dx;
            }
            break;
        case EMBED:
            for (i = 0; i < t->rows; ++i) for (j = 0; j < t->cols; ++j) a->g[t->ids[i] * t->cols + j] += t->g[i * t->cols + j];
            break;
        case NORM:
            for (i = 0; i < a->rows; ++i) {
                double dot = 0; float inv = t->cache[i];
                for (j = 0; j < a->cols; ++j) dot += (double)t->g[i * a->cols + j] * a->v[i * a->cols + j];
                for (j = 0; j < a->cols; ++j) {
                    int at = i * a->cols + j;
                    a->g[at] += inv * t->g[at] - a->v[at] * inv * inv * inv * (float)(dot / a->cols);
                }
            }
            break;
        case GELU:
            for (z = 0; z < count(t); ++z) {
                float x = a->v[z], th = tanhf(0.7978845608f * (x + 0.044715f * x * x * x));
                float deriv = 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * 0.7978845608f * (1.0f + 0.134145f * x * x);
                a->g[z] += t->g[z] * deriv;
            }
            break;
        case ATTENTION: {
            int h, d, n = t->rows, width = t->cols, hd = width / t->heads;
            float scale = 1.0f / sqrtf((float)hd);
            float *dp = allocate((size_t)n, sizeof(float));
            for (h = 0; h < t->heads; ++h) for (i = 0; i < n; ++i) {
                float *p = t->cache + ((size_t)h * n + i) * n, mean = 0;
                for (j = 0; j <= i; ++j) {
                    dp[j] = 0;
                    for (d = 0; d < hd; ++d) {
                        int qi = i * width + h * hd + d, kj = j * width + h * hd + d;
                        dp[j] += t->g[qi] * t->c->v[kj];
                        t->c->g[kj] += p[j] * t->g[qi];
                    }
                    mean += p[j] * dp[j];
                }
                for (j = 0; j <= i; ++j) {
                    float ds = p[j] * (dp[j] - mean) * scale;
                    for (d = 0; d < hd; ++d) {
                        int qi = i * width + h * hd + d, kj = j * width + h * hd + d;
                        a->g[qi] += ds * b->v[kj]; b->g[kj] += ds * a->v[qi];
                    }
                }
            }
            free(dp); break;
        }
        case XENT:
            for (i = 0; i < a->rows; ++i) for (j = 0; j < a->cols; ++j) {
                int at = i * a->cols + j;
                a->g[at] += (t->cache[at] - (j == t->ids[i] ? 1.0f : 0.0f)) * t->g[0] / (float)a->rows;
            }
            break;
        default: break;
        }
    }
}

typedef struct { int layers, width, heads, context; } Config;
typedef struct { Tensor *q, *k, *v, *o, *up, *down; } Layer;
typedef struct {
    Config config;
    Tensor *token, *position, *head, *params[MAX_PARAMS];
    Layer layer[MAX_LAYERS];
    int nparams;
    size_t weights;
    float *moment1, *moment2;
    uint64_t step, rng, corpus_hash, corpus_bytes;
    float learning_rate, weight_decay;
} Model;

static void validate_config(Config c) {
    if (c.layers < 1 || c.layers > MAX_LAYERS || c.width < 8 || c.width > 512 ||
        c.heads < 1 || c.heads > c.width || c.width % c.heads || c.context < 4 || c.context > 512)
        die("Dimensions: layers 1-8, width 8-512 divisible by heads, context 4-512.");
}
static Tensor *parameter(Model *m, int rows, int cols, float scale) {
    size_t i; Tensor *p = tensor(NULL, rows, cols, LEAF, NULL, NULL, NULL);
    if (m->nparams == MAX_PARAMS) die("Too many parameter tensors.");
    for (i = 0; i < count(p); ++i) p->v[i] = normal(&m->rng) * scale;
    m->params[m->nparams++] = p; m->weights += count(p); return p;
}
static Model *model_new(Config c, uint64_t seed) {
    int l; Model *m; validate_config(c); m = allocate(1, sizeof(*m));
    m->config = c; m->rng = seed ? seed : 1; m->learning_rate = 0.001f; m->weight_decay = 0.01f;
    m->token = parameter(m, VOCAB, c.width, 0.02f);
    m->position = parameter(m, c.context, c.width, 0.02f);
    for (l = 0; l < c.layers; ++l) {
        Layer *b = &m->layer[l]; float residual = 0.02f / sqrtf((float)(2 * c.layers));
        b->q = parameter(m, c.width, c.width, 0.02f); b->k = parameter(m, c.width, c.width, 0.02f);
        b->v = parameter(m, c.width, c.width, 0.02f); b->o = parameter(m, c.width, c.width, residual);
        b->up = parameter(m, c.width, c.width * 4, 0.02f); b->down = parameter(m, c.width * 4, c.width, residual);
    }
    m->head = parameter(m, c.width, VOCAB, 0.02f);
    m->moment1 = allocate(m->weights, sizeof(float)); m->moment2 = allocate(m->weights, sizeof(float));
    return m;
}
static void model_free(Model *m) {
    int i; for (i = 0; i < m->nparams; ++i) tensor_free(m->params[i]);
    free(m->moment1); free(m->moment2); free(m);
}
static void zero_grad(Model *m) {
    int i; for (i = 0; i < m->nparams; ++i) memset(m->params[i]->g, 0, count(m->params[i]) * sizeof(float));
}
static Tensor *forward(Model *m, Tape *tape, const int *tokens, int n) {
    int l, i, positions[512]; Tensor *x;
    if (n < 1 || n > m->config.context) die("Input length exceeds context window.");
    for (i = 0; i < n; ++i) positions[i] = i;
    x = add(tape, embed(tape, m->token, tokens, n), embed(tape, m->position, positions, n));
    for (l = 0; l < m->config.layers; ++l) {
        Layer *b = &m->layer[l]; Tensor *z = rmsnorm(tape, x), *q, *k, *v, *att, *up;
        q = matmul(tape, z, b->q); k = matmul(tape, z, b->k); v = matmul(tape, z, b->v);
        att = attention(tape, q, k, v, m->config.heads);
        x = add(tape, x, matmul(tape, att, b->o));
        up = gelu(tape, matmul(tape, rmsnorm(tape, x), b->up));
        x = add(tape, x, matmul(tape, up, b->down));
    }
    return matmul(tape, rmsnorm(tape, x), m->head);
}
static float model_loss(Model *m, const int *x, const int *y, int n, int gradients, float scale) {
    Tape tape = {0}; Tensor *logits = forward(m, &tape, x, n);
    Tensor *loss = cross_entropy(&tape, logits, y); float value = loss->v[0];
    if (!isfinite(value)) die("Nonfinite loss. Reduce the learning rate.");
    if (gradients) backward(&tape, loss, scale);
    tape_free(&tape); return value;
}
static float update(Model *m) {
    int p; size_t i, offset = 0; double norm2 = 0; float clip, correction1, correction2;
    for (p = 0; p < m->nparams; ++p) for (i = 0; i < count(m->params[p]); ++i) {
        float g = m->params[p]->g[i]; if (!isfinite(g)) die("Nonfinite gradient. Check training data and learning rate.");
        norm2 += (double)g * g;
    }
    clip = norm2 > 1.0 ? (float)(1.0 / sqrt(norm2)) : 1.0f;
    ++m->step;
    correction1 = 1.0f - (float)pow(0.9, (double)m->step);
    correction2 = 1.0f - (float)pow(0.999, (double)m->step);
    for (p = 0; p < m->nparams; ++p) {
        Tensor *t = m->params[p];
        for (i = 0; i < count(t); ++i, ++offset) {
            float g = t->g[i] * clip;
            float a = m->moment1[offset] = 0.9f * m->moment1[offset] + 0.1f * g;
            float b = m->moment2[offset] = 0.999f * m->moment2[offset] + 0.001f * g * g;
            t->v[i] -= m->learning_rate * ((a / correction1) / (sqrtf(b / correction2) + 1e-8f) + m->weight_decay * t->v[i]);
        }
    }
    return (float)sqrt(norm2);
}

/* Checkpoints: explicit little-endian fields, IEEE binary32 arrays, FNV-1a
 * checksum. Store optimizer and RNG state for deterministic continuation. */
static uint64_t hash_bytes(uint64_t h, const unsigned char *data, size_t n) {
    size_t i; for (i = 0; i < n; ++i) { h ^= data[i]; h *= UINT64_C(1099511628211); } return h;
}
#define HASH_INIT UINT64_C(14695981039346656037)
static void write_bytes(FILE *f, const void *data, size_t n, uint64_t *hash) {
    if (fwrite(data, 1, n, f) != n) die("Checkpoint write failed (disk full or access denied).");
    if (hash) *hash = hash_bytes(*hash, data, n);
}
static void read_bytes(FILE *f, void *data, size_t n, uint64_t *hash) {
    if (fread(data, 1, n, f) != n) die("Checkpoint is truncated or unreadable.");
    if (hash) *hash = hash_bytes(*hash, data, n);
}
static void put_u64(FILE *f, uint64_t value, uint64_t *hash) {
    unsigned char bytes[8]; int i; for (i = 0; i < 8; ++i) bytes[i] = (unsigned char)(value >> (8 * i));
    write_bytes(f, bytes, 8, hash);
}
static uint64_t get_u64(FILE *f, uint64_t *hash) {
    unsigned char bytes[8]; int i; uint64_t value = 0; read_bytes(f, bytes, 8, hash);
    for (i = 0; i < 8; ++i) value |= (uint64_t)bytes[i] << (8 * i); return value;
}
static void put_float(FILE *f, float value, uint64_t *hash) {
    uint32_t bits; unsigned char bytes[4]; int i; memcpy(&bits, &value, 4);
    for (i = 0; i < 4; ++i) bytes[i] = (unsigned char)(bits >> (8 * i)); write_bytes(f, bytes, 4, hash);
}
static float get_float(FILE *f, uint64_t *hash) {
    unsigned char bytes[4]; uint32_t bits = 0; float value; int i; read_bytes(f, bytes, 4, hash);
    for (i = 0; i < 4; ++i) bits |= (uint32_t)bytes[i] << (8 * i); memcpy(&value, &bits, 4);
    if (!isfinite(value)) die("Checkpoint contains nonfinite values."); return value;
}
static int exists(const char *path) { FILE *f = fopen(path, "rb"); if (!f) return 0; fclose(f); return 1; }
static void save_model(Model *m, const char *path) {
    char *tmp = allocate(strlen(path) + 5, 1), *backup = allocate(strlen(path) + 5, 1);
    FILE *f; int p, had_old; size_t i; uint64_t hash = HASH_INIT;
    sprintf(tmp, "%s.tmp", path); sprintf(backup, "%s.bak", path);
    f = fopen(tmp, "wb"); if (!f) die("Cannot create checkpoint. Create its parent directory first.");
    write_bytes(f, "SLMC0001", 8, &hash);
    put_u64(f, VERSION, &hash); put_u64(f, (uint64_t)m->config.layers, &hash);
    put_u64(f, (uint64_t)m->config.width, &hash); put_u64(f, (uint64_t)m->config.heads, &hash);
    put_u64(f, (uint64_t)m->config.context, &hash); put_u64(f, m->step, &hash); put_u64(f, m->rng, &hash);
    put_u64(f, m->corpus_hash, &hash); put_u64(f, m->corpus_bytes, &hash); put_u64(f, m->weights, &hash);
    put_float(f, m->learning_rate, &hash); put_float(f, m->weight_decay, &hash);
    for (p = 0; p < m->nparams; ++p) for (i = 0; i < count(m->params[p]); ++i) put_float(f, m->params[p]->v[i], &hash);
    for (i = 0; i < m->weights; ++i) put_float(f, m->moment1[i], &hash);
    for (i = 0; i < m->weights; ++i) put_float(f, m->moment2[i], &hash);
    put_u64(f, hash, NULL); if (fclose(f)) die("Checkpoint flush failed.");
    had_old = exists(path);
    if (had_old) {
        if (exists(backup) && remove(backup)) die("Cannot replace checkpoint backup.");
        if (rename(path, backup)) die("Cannot rotate existing checkpoint.");
    }
    if (rename(tmp, path)) {
        if (had_old) (void)rename(backup, path);
        die("Cannot publish checkpoint; previous checkpoint was retained.");
    }
    if (had_old) (void)remove(backup);
    free(tmp); free(backup);
}
static int get_dimension(FILE *f, uint64_t *hash) {
    uint64_t n = get_u64(f, hash); if (n > 512) die("Checkpoint dimension exceeds supported limits."); return (int)n;
}
static Model *load_model(const char *path) {
    FILE *f = fopen(path, "rb"); char magic[8]; Config c; Model *m;
    uint64_t hash = HASH_INIT, saved_rng, weights, step, corpus_hash, corpus_bytes, checksum;
    float lr, wd; int p; size_t i;
    if (!f) die("Cannot open checkpoint. Train a model first.");
    read_bytes(f, magic, 8, &hash);
    if (memcmp(magic, "SLMC0001", 8) || get_u64(f, &hash) != VERSION) die("Unsupported checkpoint format.");
    c.layers = get_dimension(f, &hash); c.width = get_dimension(f, &hash);
    c.heads = get_dimension(f, &hash); c.context = get_dimension(f, &hash); validate_config(c);
    step = get_u64(f, &hash); saved_rng = get_u64(f, &hash); corpus_hash = get_u64(f, &hash);
    corpus_bytes = get_u64(f, &hash); weights = get_u64(f, &hash);
    lr = get_float(f, &hash); wd = get_float(f, &hash);
    if (!saved_rng || step > UINT64_C(1000000000) || lr <= 0 || lr > 0.1f || wd < 0 || wd > 1)
        die("Invalid checkpoint training metadata.");
    m = model_new(c, 1);
    if ((uint64_t)m->weights != weights) die("Checkpoint parameter count does not match architecture.");
    m->step = step; m->rng = saved_rng; m->corpus_hash = corpus_hash; m->corpus_bytes = corpus_bytes;
    m->learning_rate = lr; m->weight_decay = wd;
    for (p = 0; p < m->nparams; ++p) for (i = 0; i < count(m->params[p]); ++i) m->params[p]->v[i] = get_float(f, &hash);
    for (i = 0; i < m->weights; ++i) m->moment1[i] = get_float(f, &hash);
    for (i = 0; i < m->weights; ++i) { m->moment2[i] = get_float(f, &hash); if (m->moment2[i] < 0) die("Negative optimizer variance in checkpoint."); }
    checksum = get_u64(f, NULL);
    if (hash != checksum || fgetc(f) != EOF) die("Checkpoint checksum or length mismatch.");
    fclose(f); return m;
}

typedef struct { unsigned char *bytes; size_t length; uint64_t hash; } Corpus;
static Corpus read_corpus(const char *path) {
    Corpus data = {0}; long length; FILE *f = fopen(path, "rb");
    if (!f) die("Cannot open corpus. Supply a local UTF-8 text file with --data.");
    if (fseek(f, 0, SEEK_END) || (length = ftell(f)) < 0 || fseek(f, 0, SEEK_SET)) die("Cannot determine corpus size.");
    if (length < 16 || (unsigned long)length > 256UL * 1024 * 1024) die("Corpus must contain 16 bytes to 256 MiB.");
    data.length = (size_t)length; data.bytes = allocate(data.length, 1);
    if (fread(data.bytes, 1, data.length, f) != data.length) die("Corpus read failed."); fclose(f);
    data.hash = hash_bytes(HASH_INIT, data.bytes, data.length); return data;
}
static void sample_window(Corpus *data, size_t start, size_t length, int n, uint64_t *rng, int *x, int *y) {
    size_t offset = start + (size_t)(rng_next(rng) % (length - (size_t)n)); int i;
    for (i = 0; i < n; ++i) { x[i] = data->bytes[offset + (size_t)i]; y[i] = data->bytes[offset + (size_t)i + 1]; }
}
static float evaluate(Model *m, Corpus *data, size_t start, size_t length, int batches) {
    uint64_t rng = 777; int i, x[512], y[512]; double loss = 0;
    for (i = 0; i < batches; ++i) {
        sample_window(data, start, length, m->config.context, &rng, x, y);
        loss += model_loss(m, x, y, m->config.context, 0, 1);
    }
    return (float)(loss / batches);
}
static void describe(Model *m) {
    printf("SLM | pure C11 | %zu parameters | %d layers | width %d | %d heads | %d byte context\n",
        m->weights, m->config.layers, m->config.width, m->config.heads, m->config.context);
    printf("step=%llu  lr=%.6g  weights=%.2f MiB  training-state=%.2f MiB\n",
        (unsigned long long)m->step, (double)m->learning_rate, m->weights * 4.0 / 1048576.0,
        m->weights * 16.0 / 1048576.0);
}

typedef struct {
    const char *data, *output, *model, *resume, *prompt, *log;
    int steps, batch, eval_every, eval_batches, generate, top_k, raw;
    int dimensions_set, lr_set;
    float lr, temperature;
    uint64_t seed;
    Config config;
} Options;
static int parse_int(const char *text, int min, int max) {
    char *end; long n; errno = 0; n = strtol(text, &end, 10);
    if (errno || end == text || *end || n < min || n > max) die("Invalid integer option."); return (int)n;
}
static float parse_float(const char *text, float min, float max) {
    char *end; float n; errno = 0; n = strtof(text, &end);
    if (errno || end == text || *end || !isfinite(n) || n < min || n > max) die("Invalid floating-point option."); return n;
}
static Options options(int argc, char **argv) {
    Options o = {0}; int i;
    o.data = "data/train.txt"; o.output = "checkpoints/slm.bin"; o.model = "checkpoints/slm.bin";
    o.prompt = "SLM is"; o.steps = 1000; o.batch = 4; o.eval_every = 100; o.eval_batches = 8;
    o.generate = 200; o.top_k = 40; o.lr = 0.001f; o.temperature = 0.8f; o.seed = 1337;
    o.config.layers = 2; o.config.width = 64; o.config.heads = 4; o.config.context = 64;
    for (i = 2; i < argc; ++i) {
        const char *key = argv[i], *value;
        if (!strcmp(key, "--raw")) { o.raw = 1; continue; }
        if (i + 1 >= argc) die("Option is missing its value."); value = argv[++i];
        if (!strcmp(key, "--data")) o.data = value;
        else if (!strcmp(key, "--out")) o.output = value;
        else if (!strcmp(key, "--model")) o.model = value;
        else if (!strcmp(key, "--resume")) o.resume = value;
        else if (!strcmp(key, "--prompt")) o.prompt = value;
        else if (!strcmp(key, "--log")) o.log = value;
        else if (!strcmp(key, "--steps")) o.steps = parse_int(value, 1, 10000000);
        else if (!strcmp(key, "--batch")) o.batch = parse_int(value, 1, 256);
        else if (!strcmp(key, "--eval-every")) o.eval_every = parse_int(value, 1, 10000000);
        else if (!strcmp(key, "--eval-batches")) o.eval_batches = parse_int(value, 1, 1000);
        else if (!strcmp(key, "--tokens")) o.generate = parse_int(value, 1, 100000);
        else if (!strcmp(key, "--top-k")) o.top_k = parse_int(value, 0, 256);
        else if (!strcmp(key, "--seed")) o.seed = (uint64_t)parse_int(value, 1, INT_MAX);
        else if (!strcmp(key, "--lr")) { o.lr = parse_float(value, 1e-7f, 0.1f); o.lr_set = 1; }
        else if (!strcmp(key, "--temperature")) o.temperature = parse_float(value, 0, 10);
        else if (!strcmp(key, "--layers")) { o.config.layers = parse_int(value, 1, 8); o.dimensions_set = 1; }
        else if (!strcmp(key, "--width")) { o.config.width = parse_int(value, 8, 512); o.dimensions_set = 1; }
        else if (!strcmp(key, "--heads")) { o.config.heads = parse_int(value, 1, 512); o.dimensions_set = 1; }
        else if (!strcmp(key, "--context")) { o.config.context = parse_int(value, 4, 512); o.dimensions_set = 1; }
        else { fprintf(stderr, "Unknown option: %s\n", key); exit(EXIT_FAILURE); }
    }
    return o;
}
static volatile sig_atomic_t interrupted = 0;
static void on_interrupt(int sig) { (void)sig; interrupted = 1; }
static void train(Options o) {
    Model *m; Corpus data; size_t split, val_length; int x[512], y[512], b, done;
    uint64_t first_step; float train_loss = 0, val_loss, grad_norm = 0; clock_t started;
    FILE *log = NULL, *probe;
    if (o.resume && o.dimensions_set) die("Resume uses checkpoint dimensions. Omit dimension flags.");
    if (exists(o.output) && (!o.resume || strcmp(o.resume, o.output))) die("Output already exists. Resume it or choose a new --out path.");
    m = o.resume ? load_model(o.resume) : model_new(o.config, o.seed);
    if (o.lr_set || !o.resume) m->learning_rate = o.lr;
    data = read_corpus(o.data);
    if (o.resume && (m->corpus_hash != data.hash || m->corpus_bytes != data.length))
        die("Resume corpus differs from checkpoint. Use the original file to preserve the split.");
    m->corpus_hash = data.hash; m->corpus_bytes = data.length;
    split = data.length * 9 / 10; val_length = data.length - split;
    if (split <= (size_t)m->config.context || val_length <= (size_t)m->config.context)
        die("Corpus is too short for a 90/10 split. Add text or reduce --context.");
    /* Verify the destination before spending time training. */
    {
        char *path = allocate(strlen(o.output) + 5, 1); sprintf(path, "%s.tmp", o.output);
        probe = fopen(path, "wb"); if (!probe) die("Cannot write output. Create its parent directory first.");
        fclose(probe); remove(path); free(path);
    }
    if (o.log) { log = fopen(o.log, "wb"); if (!log) die("Cannot create CSV log."); fprintf(log, "step,train_loss,val_loss,grad_norm,seconds\n"); }
    describe(m);
    printf("Corpus: %zu training bytes, %zu held-out bytes; no windows cross the split.\n", split, val_length);
    val_loss = evaluate(m, &data, split, val_length, o.eval_batches);
    printf("Initial held-out loss: %.4f nats/byte\n", (double)val_loss);
    if (log) { fprintf(log, "%llu,,%.6f,,0\n", (unsigned long long)m->step, (double)val_loss); fflush(log); }
    first_step = m->step; started = clock(); signal(SIGINT, on_interrupt);
    for (done = 0; done < o.steps && !interrupted; ++done) {
        zero_grad(m); train_loss = 0;
        for (b = 0; b < o.batch; ++b) {
            sample_window(&data, 0, split, m->config.context, &m->rng, x, y);
            train_loss += model_loss(m, x, y, m->config.context, 1, 1.0f / (float)o.batch) / (float)o.batch;
        }
        grad_norm = update(m);
        if ((done + 1) % o.eval_every == 0 || done + 1 == o.steps || interrupted) {
            double seconds = (double)(clock() - started) / CLOCKS_PER_SEC;
            val_loss = evaluate(m, &data, split, val_length, o.eval_batches);
            printf("step %llu | train %.4f | val %.4f | grad %.3f | %.0f bytes/s | %.1fs\n",
                (unsigned long long)m->step, (double)train_loss, (double)val_loss, (double)grad_norm,
                seconds > 0 ? (double)(m->step - first_step) * o.batch * m->config.context / seconds : 0, seconds);
            if (log) { fprintf(log, "%llu,%.6f,%.6f,%.6f,%.3f\n", (unsigned long long)m->step,
                (double)train_loss, (double)val_loss, (double)grad_norm, seconds); fflush(log); }
            save_model(m, o.output); fflush(stdout);
        }
    }
    save_model(m, o.output);
    printf("%s at step %llu. Saved %s\n", interrupted ? "Stopped cleanly" : "Training finished", (unsigned long long)m->step, o.output);
    if (log) fclose(log); free(data.bytes); model_free(m);
}

static int sample_token(const float *logits, Options o, uint64_t *rng) {
    int i, j, best = 0, order[VOCAB]; float p[VOCAB], maximum = -FLT_MAX;
    double sum = 0, sample;
    for (i = 0; i < VOCAB; ++i) {
        order[i] = i;
        p[i] = (!o.raw && ((i < 32 && i != '\n' && i != '\t') || i > 126)) ? -FLT_MAX : logits[i];
        if (p[i] > maximum) { maximum = p[i]; best = i; }
    }
    if (o.temperature == 0) return best;
    for (i = 1; i < VOCAB; ++i) { int at = order[i]; j = i; while (j > 0 && p[order[j - 1]] < p[at]) { order[j] = order[j - 1]; --j; } order[j] = at; }
    if (o.top_k) for (i = o.top_k; i < VOCAB; ++i) p[order[i]] = -FLT_MAX;
    for (i = 0; i < VOCAB; ++i) { p[i] = expf((p[i] - maximum) / o.temperature); sum += p[i]; }
    sample = uniform(rng) * sum;
    for (i = 0; i < VOCAB; ++i) { sample -= p[i]; if (sample <= 0 && p[i] > 0) return i; }
    return best;
}
static void generate(Model *m, Options o, const char *prompt, int chat_mode) {
    size_t length = strlen(prompt), i; int context[512], n = 0, at;
    uint64_t rng = o.seed; char tail[7] = {0}; int tail_length = 0;
    if (!length) die("Prompt must contain at least one byte.");
    for (i = length > (size_t)m->config.context ? length - (size_t)m->config.context : 0; i < length; ++i) context[n++] = (unsigned char)prompt[i];
    for (at = 0; at < o.generate; ++at) {
        Tape tape = {0}; Tensor *logits = forward(m, &tape, context, n);
        int token = sample_token(logits->v + (n - 1) * VOCAB, o, &rng); tape_free(&tape);
        /* Hold a short suffix so the next User: turn is not printed as an answer. */
        if (chat_mode) {
            tail[tail_length++] = (char)token;
            if (tail_length == 6 && !memcmp(tail, "\nUser:", 6)) break;
            if (tail_length == 6) { putchar((unsigned char)tail[0]); memmove(tail, tail + 1, 5); tail_length = 5; }
        } else putchar(token);
        fflush(stdout);
        if (n == m->config.context) { memmove(context, context + 1, (size_t)(n - 1) * sizeof(int)); --n; }
        context[n++] = token;
    }
    if (chat_mode && !(tail_length == 6 && !memcmp(tail, "\nUser:", 6))) fwrite(tail, 1, (size_t)tail_length, stdout);
    putchar('\n');
}
static void chat(Model *m, Options o) {
    char line[4096], prompt[4160];
    puts("SLM chat. /quit exits. Answers depend on training; use User:/SLM: examples in your corpus.");
    puts("Each turn is independent; the model keeps only its configured byte context.");
    while (1) {
        printf("You> "); fflush(stdout); if (!fgets(line, sizeof(line), stdin)) break;
        if (!strchr(line, '\n') && !feof(stdin)) { int c; while ((c = getchar()) != '\n' && c != EOF) {} puts("Input too long; use fewer than 4095 bytes."); continue; }
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "/quit")) break; if (!*line) continue;
        snprintf(prompt, sizeof(prompt), "User: %s\nSLM:", line);
        printf("SLM> "); generate(m, o, prompt, 1); ++o.seed;
    }
}

static void selftest(void) {
    Config c = {1, 8, 2, 4}; Model *m = model_new(c, 42); Model *loaded;
    int x[4] = {65, 66, 65, 67}, y[4] = {66, 65, 67, 10}, p, k, checks = 0;
    float before, after, worst = 0; const char *path = "slm-selftest.tmp";
    if (exists(path)) die("Selftest temporary file already exists; run in an empty directory.");
    zero_grad(m); before = model_loss(m, x, y, 4, 1, 1);
    for (p = 0; p < m->nparams; ++p) {
        Tensor *t = m->params[p];
        for (k = 0; k < 8; ++k) {
            size_t i = (size_t)(rng_next(&m->rng) % count(t));
            float original = t->v[i], analytic = t->g[i], numeric, plus, minus, error;
            if (p == 0) i = (size_t)x[k % 4] * (size_t)c.width + (size_t)(k % c.width);
            original = t->v[i]; analytic = t->g[i];
            t->v[i] = original + 0.002f; plus = model_loss(m, x, y, 4, 0, 1);
            t->v[i] = original - 0.002f; minus = model_loss(m, x, y, 4, 0, 1); t->v[i] = original;
            numeric = (plus - minus) / 0.004f;
            error = fabsf(analytic - numeric) / fmaxf(0.01f, fabsf(analytic) + fabsf(numeric));
            if (error > worst) worst = error;
            if (fabsf(analytic - numeric) > 0.0005f && error > 0.04f) {
                fprintf(stderr, "Gradient failed: tensor %d index %zu analytical %.7f numerical %.7f\n", p, i, (double)analytic, (double)numeric);
                die("Gradient selftest failed.");
            }
            ++checks;
        }
    }
    printf("PASS finite differences: %d parameters across all %d tensors (worst scaled error %.5f).\n", checks, m->nparams, (double)worst);
    /* Use larger standalone attention inputs as well: tiny initial Q/K
     * weights can otherwise make their numerical gradients hard to resolve. */
    {
        Tensor *q = tensor(NULL, 4, 8, LEAF, NULL, NULL, NULL);
        Tensor *key = tensor(NULL, 4, 8, LEAF, NULL, NULL, NULL);
        Tensor *v = tensor(NULL, 4, 8, LEAF, NULL, NULL, NULL);
        Tensor *inputs[3] = {q, key, v}; int targets[4] = {1, 3, 0, 7};
        Tape tape = {0}; uint64_t state = 1024; int group; size_t i;
        Tensor *att, *loss;
        for (group = 0; group < 3; ++group) for (i = 0; i < 32; ++i) inputs[group]->v[i] = normal(&state) * 0.7f;
        att = attention(&tape, q, key, v, 2); loss = cross_entropy(&tape, att, targets);
        backward(&tape, loss, 1); tape_free(&tape);
        for (group = 0; group < 3; ++group) for (i = 0; i < 32; ++i) {
            Tensor *input = inputs[group]; float original = input->v[i], values[2], numerical;
            int sign;
            for (sign = 0; sign < 2; ++sign) {
                Tape test = {0}; Tensor *a, *l;
                input->v[i] = original + (sign == 0 ? 0.002f : -0.002f);
                a = attention(&test, q, key, v, 2); l = cross_entropy(&test, a, targets);
                values[sign] = l->v[0]; tape_free(&test);
            }
            input->v[i] = original; numerical = (values[0] - values[1]) / 0.004f;
            if (fabsf(input->g[i] - numerical) > 0.00015f) die("Standalone attention finite-difference test failed.");
        }
        tensor_free(q); tensor_free(key); tensor_free(v);
        puts("PASS standalone attention: all 96 Q/K/V input gradients match finite differences.");
    }
    /* Causality: changing a future token cannot alter earlier logits. */
    {
        Tape a = {0}, b = {0}; int changed[4] = {65, 66, 65, 99}; size_t i;
        Tensor *la = forward(m, &a, x, 4), *lb = forward(m, &b, changed, 4);
        for (i = 0; i < 3 * VOCAB; ++i) if (la->v[i] != lb->v[i]) die("Causal attention selftest failed.");
        tape_free(&a); tape_free(&b); puts("PASS causal attention: future bytes do not affect earlier predictions.");
    }
    for (k = 0; k < 400; ++k) { zero_grad(m); model_loss(m, x, y, 4, 1, 1); update(m); }
    after = model_loss(m, x, y, 4, 0, 1);
    printf("Tiny-batch loss: %.4f -> %.4f.\n", (double)before, (double)after);
    if (!(after < before * 0.7f)) die("Optimizer overfit selftest failed.");
    printf("PASS optimizer: tiny-batch loss %.4f -> %.4f.\n", (double)before, (double)after);
    save_model(m, path); loaded = load_model(path);
    if (m->step != loaded->step || m->rng != loaded->rng || model_loss(loaded, x, y, 4, 0, 1) != after) die("Checkpoint round-trip failed.");
    zero_grad(m); zero_grad(loaded); model_loss(m, x, y, 4, 1, 1); model_loss(loaded, x, y, 4, 1, 1); update(m); update(loaded);
    for (p = 0; p < m->nparams; ++p) if (memcmp(m->params[p]->v, loaded->params[p]->v, count(m->params[p]) * sizeof(float))) die("Optimizer resume selftest failed.");
    puts("PASS checkpoint round-trip and exact next optimizer update.");
    remove(path); model_free(m); model_free(loaded);
    puts("SLM selftest passed.");
}
static void usage(void) {
    puts("SLM -- train our own small transformer in pure C11\n"
        "  slm train    --data data/train.txt --out checkpoints/slm.bin [options]\n"
        "  slm train    --data data/train.txt --resume checkpoints/slm.bin --steps 1000\n"
        "  slm generate --model checkpoints/slm.bin --prompt \"SLM is\" --tokens 200\n"
        "  slm chat     --model checkpoints/slm.bin\n"
        "  slm eval     --model checkpoints/slm.bin --data data/train.txt\n"
        "  slm info     --model checkpoints/slm.bin\n"
        "  slm selftest\n\n"
        "Training: --steps 1000 (additional updates) --batch 4 (accumulated windows)\n"
        "          --lr 0.001 --eval-every 100 --eval-batches 8 --seed 1337 --log run.csv\n"
        "New model: --layers 2 --width 64 --heads 4 --context 64 (byte tokens)\n"
        "Sampling: --temperature 0.8 (0=greedy) --top-k 40 (0=all) --tokens 200\n"
        "          --seed 1337 --raw (allow non-ASCII and control bytes)\n\n"
        "UTF-8 input is tokenized as bytes. No download or pretrained weights.\n"
        "Ctrl+C during training saves after the current optimizer update.");
}
int main(int argc, char **argv) {
    Options o; Model *m;
    if (sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24) die("IEEE binary32 floats are required.");
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2 || !strcmp(argv[1], "help") || !strcmp(argv[1], "--help")) { usage(); return 0; }
    if (!strcmp(argv[1], "selftest")) { if (argc != 2) die("selftest takes no options."); selftest(); return 0; }
    if (strcmp(argv[1], "train") && strcmp(argv[1], "generate") && strcmp(argv[1], "chat") && strcmp(argv[1], "info") && strcmp(argv[1], "eval")) die("Unknown command. Run slm help.");
    o = options(argc, argv);
    if (!strcmp(argv[1], "train")) { train(o); return 0; }
    m = load_model(o.model);
    if (!strcmp(argv[1], "generate")) { fputs(o.prompt, stdout); generate(m, o, o.prompt, 0); }
    else if (!strcmp(argv[1], "chat")) chat(m, o);
    else if (!strcmp(argv[1], "info")) describe(m);
    else {
        Corpus data = read_corpus(o.data); size_t split = data.length * 9 / 10;
        if (m->corpus_hash != data.hash || m->corpus_bytes != data.length) die("Evaluation requires the training corpus to reproduce its held-out split.");
        if (data.length - split <= (size_t)m->config.context) die("Held-out corpus is too short.");
        printf("Held-out loss: %.6f nats/byte\n", (double)evaluate(m, &data, split, data.length - split, o.eval_batches)); free(data.bytes);
    }
    model_free(m); return 0;
}
