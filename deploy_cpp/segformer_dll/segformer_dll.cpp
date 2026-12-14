#include "segformer_dll.h"

#include <windows.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

// 与 CMakeLists.txt 的 DLL 目标 / segformer_dll.vcxproj 保持一致：本 DLL 编译并使用
// 本目录下的自包含副本。若包装层包含 ..\src 的头文件而实现编译本目录副本，
// 两份头文件一旦漂移，同一 DLL 的不同 TU 会看到不同的类布局（ODR 违规）。
#include "seg_pipeline.hpp"
#include "trt_engine.hpp"

namespace {

// 与 sweep_eval.py 完全一致的口径：tile 由引擎决定(640)，stride 448，batch 16。
// Softmax 置信度阈值默认 0.5，可通过 SegSetConfidenceThreshold 调整。
const SegConfig kConfig{};

thread_local std::string tlsError;

void setError(const std::string& msg) {
    tlsError = msg;
}

struct Handle {
    TrtEngine engine;
    SegPipeline pipe;
    cv::Mat lastInput;   // 原图副本（叠加图要用；copyTo 复用缓冲，不每帧重新分配）
    cv::Mat lastLabels;  // 最近一次 Forward 的语义图（0=背景，1..numClasses-1=前景类）
    cv::Mat lastOverlay; // 叠加图输出缓冲，SegGetOverlay 每帧复用，不再 clone 原图
    // computeStat 的复用缓冲：避免每帧重新分配数十 MB（statLabels 全图 CV_32S 约 31MB）
    cv::Mat statBin;        // CV_8U  H x W，(labels == c) 的二值图
    cv::Mat statLabels;     // CV_32S H x W，连通域标签
    cv::Mat statStats;      // CV_32S N x 5
    cv::Mat statCentroids;  // CV_64F N x 2
    // 引擎类别数（SegLoad 成功后从 pipeline 读取，未加载为 0）。
    // 按类别的统计存下面的变长数组，不进 SegStat 定长结构体——类别数不影响 ABI。
    int numClasses = 0;
    std::vector<long long> pxAll;    // [numClasses] 各类像素总数
    std::vector<int> ncompAll;       // [numClasses] 各类连通域真实总数（ncompAll[0] 恒 0）
    float confidenceThreshold = 0.5f;
    bool loaded = false;
    bool statValid = false;
    SegStat stat{};
};

Handle* asHandle(void* p) {
    return static_cast<Handle*>(p);
}

// 对 lastLabels 做像素统计 + 连通域分析（按需调用，结果缓存在 handle 里）
void computeStat(Handle* h) {
    const int nc = h->numClasses;
    h->pxAll.assign(nc, 0);
    h->ncompAll.assign(nc, 0);
    SegStat& s = h->stat;
    std::memset(&s, 0, sizeof(s));
    const cv::Mat& lab = h->lastLabels;

    for (int y = 0; y < lab.rows; ++y) {
        const uchar* p = lab.ptr<uchar>(y);
        for (int x = 0; x < lab.cols; ++x) {
            const int c = p[x] < nc ? p[x] : 0;  // 防御越界标签
            h->pxAll[c]++;
        }
    }
    // 有任一前景类像素即为缺陷（不按具体类名判断，语义由调用方按 id2label 解释）
    s.ng = 0;
    for (int c = 1; c < nc; ++c) {
        if (h->pxAll[c] > 0) {
            s.ng = 1;
            break;
        }
    }

    // 全背景（OK 品）：没有前景类像素，连通域结果必然为空，直接返回。
    // 这一步能省掉两遍全图连通的扫描，是每帧最大的单项优化之一。
    if (s.ng == 0) {
        s.nbox = 0;
        return;
    }

    struct Comp {
        int cls, x, y, w, h;
        long long px;
    };
    std::vector<Comp> comps;

    for (int c = 1; c < nc; ++c) {
        if (h->pxAll[c] == 0) {  // 该类没有像素，不必扫全图
            continue;
        }
        // 复用 statBin/statLabels/statStats/statCentroids，避免每帧几十 MB 的分配。
        // compare 对 8U 输入输出 8U（0/255），与原 (lab == c) 等价。
        cv::compare(lab, cv::Scalar(c), h->statBin, cv::CMP_EQ);
        const int n = cv::connectedComponentsWithStats(h->statBin, h->statLabels,
                                                       h->statStats, h->statCentroids, 8,
                                                       CV_32S);
        h->ncompAll[c] = n > 0 ? n - 1 : 0;  // 0 号是背景连通域，不算
        for (int i = 1; i < n; ++i) {
            Comp cp;
            cp.cls = c;
            cp.x = h->statStats.at<int>(i, cv::CC_STAT_LEFT);
            cp.y = h->statStats.at<int>(i, cv::CC_STAT_TOP);
            cp.w = h->statStats.at<int>(i, cv::CC_STAT_WIDTH);
            cp.h = h->statStats.at<int>(i, cv::CC_STAT_HEIGHT);
            cp.px = h->statStats.at<int>(i, cv::CC_STAT_AREA);
            comps.push_back(cp);
        }
    }

    // 按面积降序：SEG_MAX_BOX 装不下时丢掉的是最小的那些，而 ncomp[] 报的是真实总数，
    // 所以截断不会被掩盖。
    std::sort(comps.begin(), comps.end(),
              [](const Comp& a, const Comp& b) { return a.px > b.px; });
    const int n = static_cast<int>(std::min<std::size_t>(comps.size(), SEG_MAX_BOX));
    s.nbox = n;
    for (int i = 0; i < n; ++i) {
        s.boxCls[i] = comps[i].cls;
        s.boxX[i] = comps[i].x;
        s.boxY[i] = comps[i].y;
        s.boxW[i] = comps[i].w;
        s.boxH[i] = comps[i].h;
        s.boxPx[i] = comps[i].px;
    }
}

// 本次 Forward 没有产出有效结果时作废上一帧：释放三类结果缓冲并让统计失效，
// 之后 SegGetOverlay / SegGetMask 返回 nullptr（no result yet），SegGetStat 返回空统计。
// 必须传非空 handle——空句柄分支（返回 1）没有对象可清。
void clearResult(Handle* h) {
    h->statValid = false;
    h->lastInput.release();
    h->lastLabels.release();
    h->lastOverlay.release();
}

// 把 cv::Mat 拷成调用方负责释放的裸缓冲
const char* copyOut(const cv::Mat& m, int& width, int& height, int& step, int& channels) {
    width = m.cols;
    height = m.rows;
    step = static_cast<int>(m.step);
    channels = m.channels();
    const std::size_t n = m.step * m.rows;
    char* buf = new char[n];
    std::memcpy(buf, m.data, n);
    return buf;
}

}  // namespace

// ============================================================================

void* SegCreate() {
    try {
        return new Handle();
    } catch (const std::exception& e) {
        setError(std::string("SegCreate: ") + e.what());
        return nullptr;
    }
}

void SegDestroy(void* model) {
    delete asHandle(model);
}

bool SegSetConfidenceThreshold(void* model, float threshold) {
    Handle* h = asHandle(model);
    if (!h) {
        setError("SegSetConfidenceThreshold: null model handle");
        return false;
    }
    std::string err;
    if (!h->pipe.setConfidenceThreshold(threshold, err)) {
        setError("SegSetConfidenceThreshold: " + err);
        return false;
    }
    h->confidenceThreshold = threshold;
    return true;
}

bool SegLoad(const char* enginePath, void* model) {
    Handle* h = asHandle(model);
    if (!h) {
        setError("SegLoad: null model handle");
        return false;
    }
    if (!enginePath || !*enginePath) {
        setError("SegLoad: empty engine path");
        return false;
    }
    // 从这一刻起模型处于“加载中”：下面任何一步失败，engine.load()/pipe.init()
    // 都可能已经释放了旧资源，绝不能让 SegForward 误以为模型仍可用。
    // 同时丢掉上一模型的结果，避免重新加载后 GetOverlay/GetMask 返回旧帧。
    h->loaded = false;
    h->statValid = false;
    h->lastInput.release();
    h->lastLabels.release();
    h->lastOverlay.release();
    h->statBin.release();
    h->statLabels.release();
    h->statStats.release();
    h->statCentroids.release();

    try {
        std::string err;
        if (!h->engine.load(enginePath, err)) {
            setError("SegLoad: " + err);
            return false;
        }
        SegConfig cfg = kConfig;
        cfg.confidenceThreshold = h->confidenceThreshold;
        if (!h->pipe.init(h->engine, cfg, err)) {
            setError("SegLoad: pipeline init: " + err);
            return false;
        }
    } catch (const std::exception& e) {
        // 不允许异常穿过 C ABI（C# P/Invoke 侧是未定义行为）
        setError(std::string("SegLoad: ") + e.what());
        return false;
    }

    h->loaded = true;
    // 引擎类别数：pipe.init 已按输出张量维度覆盖 cfg.numClasses
    h->numClasses = h->pipe.numClasses();
    h->pxAll.assign(h->numClasses, 0);
    h->ncompAll.assign(h->numClasses, 0);
    return true;
}

int SegForward(unsigned char* bgrData, int width, int height, int stride, void* model) {
    Handle* h = asHandle(model);
    if (!h) {
        setError("SegForward: null model handle");
        return 1;
    }
    if (!h->loaded) {
        clearResult(h);
        setError("SegForward: model not loaded (call SegLoad first)");
        return 2;
    }
    if (!bgrData || width <= 0 || height <= 0 || stride <= 0) {
        clearResult(h);
        setError("SegForward: bad image arguments");
        return 3;
    }

    try {
        const cv::Mat src(height, width, CV_8UC3, bgrData, static_cast<std::size_t>(stride));
        src.copyTo(h->lastInput);
        std::string err;
        if (!h->pipe.inferImage(h->lastInput, h->lastLabels, err)) {
            clearResult(h);
            setError("SegForward: " + err);
            return 4;
        }
    } catch (const std::exception& e) {
        clearResult(h);
        setError(std::string("SegForward: ") + e.what());
        return 5;
    }

    h->statValid = false;
    return 0;
}

// 只推理、不保存原图、不生成叠加图。省掉 lastInput.copyTo 与后续 overlay 的全部开销。
// 行为与 50 系列保持一致：不主动释放上一帧的 lastInput。
int SegForwardMask(unsigned char* bgrData, int width, int height, int stride, void* model) {
    Handle* h = asHandle(model);
    if (!h) {
        setError("SegForwardMask: null model handle");
        return 1;
    }
    if (!h->loaded) {
        clearResult(h);
        setError("SegForwardMask: model not loaded (call SegLoad first)");
        return 2;
    }
    if (!bgrData || width <= 0 || height <= 0 || stride <= 0) {
        clearResult(h);
        setError("SegForwardMask: bad image arguments");
        return 3;
    }

    try {
        // 直接引用调用方内存（LockBits 期间有效）；inferImage 内部不会长期持有它。
        const cv::Mat src(height, width, CV_8UC3, bgrData, static_cast<std::size_t>(stride));
        std::string err;
        if (!h->pipe.inferImage(src, h->lastLabels, err)) {
            clearResult(h);
            setError("SegForwardMask: " + err);
            return 4;
        }
    } catch (const std::exception& e) {
        clearResult(h);
        setError(std::string("SegForwardMask: ") + e.what());
        return 5;
    }

    h->statValid = false;
    return 0;
}

const char* SegGetOverlay(int& width, int& height, int& step, int& channels, void* model) {
    Handle* h = asHandle(model);
    if (!h || h->lastInput.empty() || h->lastLabels.empty()) {
        setError("SegGetOverlay: no result yet (call SegForward first)");
        return nullptr;
    }
    try {
        // 写入复用的 lastOverlay，避免每帧 clone 一份 23MB 原图
        segOverlayInto(h->lastInput, h->lastLabels, h->lastOverlay, 0.5f);
        return copyOut(h->lastOverlay, width, height, step, channels);
    } catch (const std::exception& e) {
        setError(std::string("SegGetOverlay: ") + e.what());
        return nullptr;
    }
}

const char* SegGetMask(int& width, int& height, int& step, int& channels, void* model) {
    Handle* h = asHandle(model);
    if (!h || h->lastLabels.empty()) {
        setError("SegGetMask: no result yet (call SegForward first)");
        return nullptr;
    }
    try {
        return copyOut(h->lastLabels, width, height, step, channels);
    } catch (const std::exception& e) {
        setError(std::string("SegGetMask: ") + e.what());
        return nullptr;
    }
}

void SegFreeImage(const char* imageData) {
    delete[] imageData;
}

int SegGetNumClasses(void* model) {
    Handle* h = asHandle(model);
    return h ? h->numClasses : 0;
}

void SegGetStat(void* model, SegStat* out, long long* px, int pxCap, int* ncomp, int ncompCap) {
    if (out) std::memset(out, 0, sizeof(SegStat));

    Handle* h = asHandle(model);
    if (!h || h->lastLabels.empty()) {
        setError("SegGetStat: no result yet (call SegForward first)");
        return;
    }
    try {
        if (!h->statValid) {
            computeStat(h);
            h->statValid = true;
        }
        if (out) *out = h->stat;
        // 按类别统计走调用方分配的变长数组：与 YOLO 部署 ResultPara 同一思路，
        // 类别数不进 ABI，换任意类别数的引擎都无需重编 C#。
        if (px && pxCap > 0) {
            const int n = std::min(pxCap, h->numClasses);
            std::copy(h->pxAll.begin(), h->pxAll.begin() + n, px);
        }
        if (ncomp && ncompCap > 0) {
            const int n = std::min(ncompCap, h->numClasses);
            std::copy(h->ncompAll.begin(), h->ncompAll.begin() + n, ncomp);
        }
    } catch (const std::exception& e) {
        setError(std::string("SegGetStat: ") + e.what());
    }
}

int SegStatSize() {
    return static_cast<int>(sizeof(SegStat));
}

const char* SegLastError() {
    // 线程局部缓冲：调用方拿到后应立即拷走
    return tlsError.c_str();
}

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    (void)hModule;
    (void)ul_reason_for_call;
    (void)lpReserved;
    return TRUE;
}
