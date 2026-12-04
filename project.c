#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

// The generator's largest grid is 70 x 70. Five cells of padding also
// cover the vector loads at the right edge of a run's last DP block.
enum { N = 70, STRIDE = 76, MAX_CELLS = N * N };
static int width, height, area;
static int clues[2 * N][STRIDE], count[2 * N], slack[2 * N],
    start[2 * N][STRIDE];
static double x[2 * MAX_CELLS], best_miss;
static uint8_t y[2 * MAX_CELLS], answer[2 * MAX_CELLS];
static double prefix[STRIDE], value[STRIDE], weight[MAX_CELLS];
static uint8_t accepted[STRIDE][STRIDE];
static uint64_t chosen[STRIDE][STRIDE];
static int ip[STRIDE], iv[STRIDE];
static int16_t sp[STRIDE + 8], sv[STRIDE + 8];
static int quant;
void precision(int multiplier) { quant = multiplier; }
static int strip_row[N][STRIDE], strip_col[N][STRIDE], row_sum[N], col_sum[N];
static uint32_t seed;
static int iterations, elapsed;
static double gain[MAX_CELLS], decay, boost;
static double velocity[MAX_CELLS];
static double inertia, feedback, spatial;
static double diffuse[MAX_CELLS], aux[MAX_CELLS];
void diffusion(double attenuation, double strength, double cross) {
  inertia = attenuation;
  feedback = strength;
  spatial = cross;
}
void adapt(double retention, double difficulty) {
  decay = retention;
  boost = difficulty;
  for (int k = 0; k < area; k++)
    gain[k] = 1;
}

void *memset(void *p, int v, size_t n) {
  for (size_t i = 0; i < n; i++)
    ((unsigned char *)p)[i] = v;
  return p;
}
void *memcpy(void *d, const void *s, size_t n) {
  for (size_t i = 0; i < n; i++)
    ((unsigned char *)d)[i] = ((const unsigned char *)s)[i];
  return d;
}
int clue_buffer(void) { return (int)(uintptr_t)clues; }
int grid_buffer(void) { return (int)(uintptr_t)answer; }
void seed_region(int cx, int cy, int rx, int ry, double outside, double noise,
                 uint32_t random_seed) {
  seed = random_seed;
  for (int j = 0, k = 0; j < height; j++)
    for (int i = 0; i < width; i++, k++) {
      double dx = (double)(i - cx) / rx, dy = (double)(j - cy) / ry;
      double confidence = dx * dx + dy * dy < 1 ? .15 : outside;
      for (int side = 0; side < 2; side++) {
        seed = seed * 1664525u + 1013904223u;
        double r = seed / 4294967296.0 - .5;
        x[k + side * area] =
            confidence * (answer[(1 - side) * area + k] - .5) + noise * r;
      }
    }
  elapsed = 0;
  best_miss = 2 * area;
}
int used_iterations(void) { return iterations; }
void configure(int w, int h) {
  width = w;
  height = h;
  area = w * h;
  for (int l = 0; l < w + h; l++) {
    int total = 0, runs = 0;
    while (clues[l][runs]) {
      start[l][runs] = total;
      total += clues[l][runs++] + 1;
    }
    slack[l] = (l < h ? w : h) + 2 - total;
    count[l] = runs;
  }
}

static int16_t discrete[2 * MAX_CELLS];
static void project(int l, const double *in, uint8_t *out) {
  const int row = l < height, n = row ? width : height, f = row ? 1 : width,
            d = row ? l * width : l - height;
  const int s = slack[l], blocks = count[l];
  if (quant) {
    int pos = 0, neg = 0;
    for (int j = 0, k = d; j < n; j++, k += f) {
      int q = in ? (int)(quant * in[k]) : discrete[k + (row ? 0 : area)];
      ip[j + 1] = ip[j] + q;
      sp[j + 1] = (int16_t)ip[j + 1];
      if (q > 0)
        pos += q;
      else
        neg += q;
    }
    if (pos < 32767 && neg > -32767) {
      memset(sv, 0, ((s + 7) & ~7) * sizeof(int16_t));
      for (int i = 0; i < blocks; i++) {
        int a = start[l][i], b = a + clues[l][i];
        v128_t carry = wasm_i16x8_splat(-32768);
        for (int j = 0; j < s; j += 8) {
          v128_t u = wasm_i16x8_add(wasm_v128_load(sv + j),
                                    wasm_i16x8_sub(wasm_v128_load(sp + b + j),
                                                   wasm_v128_load(sp + a + j)));
          v128_t v = wasm_i16x8_max(
              u, wasm_i16x8_shuffle(u, u, 0, 0, 1, 2, 3, 4, 5, 6));
          v = wasm_i16x8_max(v,
                             wasm_i16x8_shuffle(v, v, 0, 0, 0, 1, 2, 3, 4, 5));
          v = wasm_i16x8_max(v,
                             wasm_i16x8_shuffle(v, v, 0, 0, 0, 0, 0, 1, 2, 3));
          v = wasm_i16x8_max(v, carry);
          carry = wasm_i16x8_shuffle(v, v, 7, 7, 7, 7, 7, 7, 7, 7);
          wasm_v128_store(sv + j, v);
          accepted[i][j >> 3] = wasm_i16x8_bitmask(wasm_i16x8_eq(v, u));
        }
      }
      for (int i = blocks - 1, j = s - 1; i >= 0; i--) {
        while (!(accepted[i][j >> 3] & (1 << (j & 7))))
          j--;
        int k = d + (start[l][i] + j) * f;
        for (int t = 0; t < clues[l][i]; t++, k += f)
          out[k] = 1;
      }
      return;
    }
    memset(iv, 0, ((s + 3) & ~3) * sizeof(int));
    for (int i = 0; i < blocks; i++) {
      int a = start[l][i], b = a + clues[l][i];
      v128_t carry = wasm_i32x4_splat(-2147483647);
      for (int j = 0; j < s; j += 4) {
        v128_t u = wasm_i32x4_add(wasm_v128_load(iv + j),
                                  wasm_i32x4_sub(wasm_v128_load(ip + b + j),
                                                 wasm_v128_load(ip + a + j)));
        v128_t v = wasm_i32x4_max(u, wasm_i32x4_shuffle(u, u, 0, 0, 1, 2));
        v = wasm_i32x4_max(v, wasm_i32x4_shuffle(v, v, 0, 0, 0, 1));
        v = wasm_i32x4_max(v, carry);
        carry = wasm_i32x4_shuffle(v, v, 3, 3, 3, 3);
        wasm_v128_store(iv + j, v);
        accepted[i][j >> 2] = wasm_i32x4_bitmask(wasm_i32x4_eq(v, u));
      }
    }
    for (int i = blocks - 1, j = s - 1; i >= 0; i--) {
      while (!(accepted[i][j >> 2] & (1 << (j & 3))))
        j--;
      int k = d + (start[l][i] + j) * f;
      for (int t = 0; t < clues[l][i]; t++, k += f)
        out[k] = 1;
    }
    return;
  }
  for (int j = 0, k = d; j < n; j++, k += f)
    prefix[j + 1] = prefix[j] + in[k];
  memset(value, 0, ((s + 3) & ~3) * sizeof(double));
  for (int i = 0; i < blocks; i++) {
    const int a = start[l][i], b = a + clues[l][i];
    v128_t high = wasm_f64x2_splat(-__builtin_inf());
    for (int j = 0; j < s; j += 2) {
      v128_t score =
          wasm_f64x2_sub(wasm_f64x2_add(wasm_v128_load(value + j),
                                        wasm_v128_load(prefix + j + b)),
                         wasm_v128_load(prefix + j + a));
      v128_t left = wasm_i64x2_shuffle(high, score, 1, 2);
      v128_t threshold = wasm_f64x2_max(high, left);
      wasm_v128_store(chosen[i] + j, wasm_f64x2_ge(score, threshold));
      v128_t result = wasm_f64x2_max(score, threshold);
      wasm_v128_store(value + j, result);
      high = wasm_i64x2_shuffle(result, result, 1, 1);
    }
  }
  for (int i = blocks - 1, j = s - 1; i >= 0; i--) {
    while (!chosen[i][j])
      j--;
    int k = d + (start[l][i] + j) * f;
    for (int t = 0; t < clues[l][i]; t++, k += f)
      out[k] = 1;
  }
}
static void adjust(int it, int size, double local, double global) {
  memset(row_sum, 0, height * sizeof(int));
  memset(col_sum, 0, width * sizeof(int));
  int idx[N], idy[N], z = (it >> 4) % size;
  for (int i = 0; i < width; i++) {
    idx[i] = (i + z) / size;
    memset(strip_col[i], 0, ((height + z) / size + 1) * sizeof(int));
  }
  for (int j = 0; j < height; j++) {
    idy[j] = (j + z) / size;
    memset(strip_row[j], 0, ((width + z) / size + 1) * sizeof(int));
  }
  for (int j = 0, k = 0; j < height; j++)
    for (int i = 0; i < width; i++, k++) {
      int delta = y[k] - y[area + k];
      if (delta) {
        row_sum[j] += delta;
        col_sum[i] += delta;
        strip_row[j][idx[i]] += delta;
        strip_col[i][idy[j]] += delta;
      }
    }
  for (int j = 0, k = 0; j < height; j++)
    for (int i = 0; i < width; i++, k++) {
      double delta = local * (strip_row[j][idx[i]] + strip_col[i][idy[j]]) +
                     global * (row_sum[j] + col_sum[i]);
      x[k] -= delta;
      x[k + area] += delta;
    }
}
static double uniform(void) {
  seed = 1664525u * seed + 1013904223u;
  return seed / 4294967296.0 - .5;
}
void restart(int init, uint32_t initial_seed) {
  seed = initial_seed;
  best_miss = area + 1;
  elapsed = 0;
  for (int k = 0; k < 2 * area; k++) {
    if (init == 1) {
      seed *= 69069u;
      x[k] = (int32_t)seed / 2e9;
    } else
      x[k] = init == 2 ? uniform() : 0;
  }
}
int search(double g, int limit, int size, double local, double global) {
  for (iterations = 0; iterations < limit;) {
    int it = elapsed++;
    iterations++;
    memset(y, 0, 2 * area);
    for (int side = 0; side < 2; side++) {
      double *own = x + side * area;
      if (boost)
        for (int k = 0; k < area; k++)
          weight[k] = gain[k] * (own[k] - .25 / g);
      for (int l = side ? height : 0; l < (side ? height + width : height); l++)
        project(l, boost ? weight : own, y + side * area);
    }
    int miss = 0;
    for (int k = 0; k < area; k++)
      miss += y[k] ^ y[area + k];
    if (miss < best_miss) {
      best_miss = miss;
      memcpy(answer, y, 2 * area);
      if (!miss)
        break;
    }
    {
      for (int k = 0; k < area; k++) {
        x[k] -= g * (x[k] + x[area + k]) - y[area + k];
        x[area + k] -= g * (x[k] + x[area + k]) - y[k];
      }
      if (size)
        adjust(it, size, local, global);
      if (feedback) {
        for (int k = 0; k < area; k++)
          diffuse[k] = y[k] - y[k + area];
        for (int j = 0; j < height; j++) {
          double left = 0, right = 0;
          for (int i = 0; i < width; i++) {
            int k = j * width + i;
            aux[k] = left;
            left = inertia * (left + diffuse[k]);
          }
          for (int i = width; i--;) {
            int k = j * width + i;
            aux[k] += right;
            right = inertia * (right + diffuse[k]);
          }
        }
        for (int i = 0; i < width; i++) {
          double top = 0, bottom = 0;
          for (int j = 0; j < height; j++) {
            int k = j * width + i;
            velocity[k] = top;
            top = inertia * (top + diffuse[k] + spatial * aux[k]);
          }
          for (int j = height; j--;) {
            int k = j * width + i;
            velocity[k] += bottom;
            bottom = inertia * (bottom + diffuse[k] + spatial * aux[k]);
          }
        }
        for (int k = 0; k < area; k++) {
          double d = feedback * (aux[k] + velocity[k]);
          x[k] -= d;
          x[k + area] += d;
        }
      }
      if (boost)
        for (int k = 0; k < area; k++)
          gain[k] += decay * (1 + boost * (y[k] ^ y[k + area]) - gain[k]);
    }
  }
  return (int)best_miss;
}

// Integer trajectory: the scale sets the number of fractional bits retained
// by the agreement update. Projection uses an exact integer dynamic program.
int integer_search(int g, int steps, int scale, int size, int local, int global,
                   int init, uint32_t initial_seed) {
  seed = initial_seed;
  quant = 1;
  best_miss = area + 1;
  for (int k = 0; k < 2 * area; k++)
    discrete[k] = init ? (int)(scale * uniform()) : 0;
  for (iterations = 0; iterations < steps;) {
    int it = iterations++;
    memset(y, 0, 2 * area);
    for (int l = 0; l < width + height; l++)
      project(l, 0, y + (l < height ? 0 : area));
    int m = 0;
    for (int k = 0; k < area; k++) {
      m += y[k] ^ y[k + area];
      int a = discrete[k], b = discrete[k + area];
      a += scale * y[k + area] - ((g * (a + b) + 128) >> 8);
      b += scale * y[k] - ((g * (a + b) + 128) >> 8);
      discrete[k] = a;
      discrete[k + area] = b;
    }
    if (m < best_miss) {
      best_miss = m;
      memcpy(answer, y, 2 * area);
      if (!m)
        break;
    }
    int ix[N], jy[N], shift = (it >> 4) % size;
    memset(row_sum, 0, height * sizeof(int));
    memset(col_sum, 0, width * sizeof(int));
    for (int i = 0; i < width; i++) {
      ix[i] = (i + shift) / size;
      memset(strip_col[i], 0, ((height + shift) / size + 1) * sizeof(int));
    }
    for (int j = 0; j < height; j++) {
      jy[j] = (j + shift) / size;
      memset(strip_row[j], 0, ((width + shift) / size + 1) * sizeof(int));
    }
    for (int j = 0, k = 0; j < height; j++)
      for (int i = 0; i < width; i++, k++) {
        int d = y[k] - y[area + k];
        if (d) {
          row_sum[j] += d;
          col_sum[i] += d;
          strip_row[j][ix[i]] += d;
          strip_col[i][jy[j]] += d;
        }
      }
    for (int j = 0, k = 0; j < height; j++)
      for (int i = 0; i < width; i++, k++) {
        int d = local * (strip_row[j][ix[i]] + strip_col[i][jy[j]]) +
                global * (row_sum[j] + col_sum[i]);
        discrete[k] -= d;
        discrete[k + area] += d;
      }
  }
  return (int)best_miss;
}
