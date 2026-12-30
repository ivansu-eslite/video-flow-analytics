// 橢圓馬賽克，由 mosaic.py 編譯與呼叫。GRID、GRAY 編譯時從 constants.py 帶入。
//
// 一格畫面分兩步：cell_sums 先從原圖算出每塊的總和，draw 再把橢圓內的像素改成那一塊的平均。
// 分兩步是因為框會重疊：邊讀邊寫的話，結果會隨哪條執行緒先跑而變。
//
// 每個框先處理亮度、再處理色度（長寬各一半，U、V 交錯）。框的座標與畫面的長寬都是偶數。

struct Box {
    int x1, y1, x2, y2;  // 放大後的矩形，可以超出畫面
    int gray;            // 1 = 太小，填灰
    int rows, pixels;    // 同一格裡排在前面的框，在畫面內共佔幾列、幾個像素（亮度）
};

// 某個框在某個平面上落在畫面內的部分；plane 0 是亮度、1 是色度
struct View {
    int x, y, w, h;
};

__device__ __forceinline__ View view_of(const Box& b, int plane, int width, int height) {
    View v;
    v.x = max(b.x1, 0) >> plane;
    v.y = max(b.y1, 0) >> plane;
    v.w = (min(b.x2, width) >> plane) - v.x;
    v.h = (min(b.y2, height) >> plane) - v.y;
    return v;
}

// 第 item 件工作屬於哪個框：最後一個「前面累計 <= item」的框
__device__ __forceinline__ int find_box(const Box* boxes, int n, int Box::*before, int shift, int item) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if ((boxes[mid].*before >> shift) <= item) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// 長 len 切成 cells 塊，第 cell 塊從哪裡開始；像素 i 屬於第 i * cells / len 塊
__device__ __forceinline__ int cell_start(int cell, int cells, int len) {
    return (cell * len + cells - 1) / cells;
}

__device__ __forceinline__ bool in_ellipse(const Box& b, int plane, int x, int y) {
    int x1 = b.x1 >> plane, y1 = b.y1 >> plane, w = (b.x2 >> plane) - x1, h = (b.y2 >> plane) - y1;
    if (x < x1 || x >= x1 + w || y < y1 || y >= y1 + h) return false;
    // float64 在顯示卡上很慢：先用 float32 判，離邊界近到捨入可能影響結果時才用
    float fx = (2 * (x - x1) + 1) / (float)w - 1, fy = (2 * (y - y1) + 1) / (float)h - 1;
    float d = fx * fx + fy * fy;
    if (d < 0.9999f) return true;
    if (d > 1.0001f) return false;
    // 像素中心在橢圓內（含邊上）就算
    double ex = ((x - x1) + 0.5) / (double)w * 2 - 1, ey = ((y - y1) + 0.5) / (double)h * 2 - 1;
    return ex * ex + ey * ey <= 1;
}

// 一條執行緒負責某個框的某一列、橫向第幾塊；sums 是 [框][Y、U、V][GRID][GRID]
extern "C" __global__ void cell_sums(const unsigned char* luma, int luma_pitch,
                                     const unsigned char* chroma, int chroma_pitch,
                                     int width, int height, const Box* boxes, int n,
                                     int luma_rows, unsigned* sums, int total) {
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= total) return;
    int cx = item % GRID, row = item / GRID;
    int plane = row >= luma_rows;
    if (plane) row -= luma_rows;
    int index = find_box(boxes, n, &Box::rows, plane, row);
    const Box& b = boxes[index];
    View v = view_of(b, plane, width, height);
    int columns = min(GRID, v.w), lines = min(GRID, v.h);
    if (b.gray || cx >= columns) return;
    int y = row - (b.rows >> plane);
    int from = cell_start(cx, columns, v.w), to = cell_start(cx + 1, columns, v.w);
    unsigned* out = sums + (index * 3 * GRID + y * lines / v.h) * GRID + cx;
    if (plane == 0) {
        const unsigned char* p = luma + (size_t)(v.y + y) * luma_pitch + v.x;
        unsigned sum = 0;
        for (int x = from; x < to; x++) sum += p[x];
        atomicAdd(out, sum);
    } else {
        const unsigned char* p = chroma + (size_t)(v.y + y) * chroma_pitch + 2 * v.x;
        unsigned u = 0, w = 0;
        for (int x = from; x < to; x++) { u += p[2 * x]; w += p[2 * x + 1]; }
        atomicAdd(out + GRID * GRID, u);
        atomicAdd(out + 2 * GRID * GRID, w);
    }
}

// 一條執行緒負責某個框的某個像素
extern "C" __global__ void draw(unsigned char* luma, int luma_pitch,
                                unsigned char* chroma, int chroma_pitch,
                                int width, int height, const Box* boxes, int n,
                                int luma_pixels, const unsigned* sums, int total) {
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= total) return;
    int plane = item >= luma_pixels;
    if (plane) item -= luma_pixels;
    int index = find_box(boxes, n, &Box::pixels, 2 * plane, item);
    const Box& b = boxes[index];
    View v = view_of(b, plane, width, height);
    item -= b.pixels >> (2 * plane);
    int x = item % v.w, y = item / v.w;
    if (!in_ellipse(b, plane, v.x + x, v.y + y)) return;
    // 重疊的地方只由最後面（最新）的框畫，結果才固定
    for (int later = index + 1; later < n; later++)
        if (in_ellipse(boxes[later], plane, v.x + x, v.y + y)) return;
    unsigned first = GRAY, second = GRAY;
    if (!b.gray) {
        int columns = min(GRID, v.w), lines = min(GRID, v.h);
        int cx = x * columns / v.w, cy = y * lines / v.h;
        unsigned area = (cell_start(cx + 1, columns, v.w) - cell_start(cx, columns, v.w))
                      * (cell_start(cy + 1, lines, v.h) - cell_start(cy, lines, v.h));
        const unsigned* sum = sums + ((index * 3 + plane) * GRID + cy) * GRID + cx;
        first = (2 * sum[0] + area) / (2 * area);
        if (plane) second = (2 * sum[GRID * GRID] + area) / (2 * area);
    }
    if (plane == 0) {
        luma[(size_t)(v.y + y) * luma_pitch + v.x + x] = first;
    } else {
        unsigned char* p = chroma + (size_t)(v.y + y) * chroma_pitch + 2 * (v.x + x);
        p[0] = first;
        p[1] = second;
    }
}
