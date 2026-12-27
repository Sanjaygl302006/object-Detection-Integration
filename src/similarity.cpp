#include "similarity.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace odi {

// --------------------------------------------------------------- features --

cv::Mat colorHistogram(const cv::Mat& bgr) {
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    const int   channels[] = {0, 1};
    const int   histSize[] = {16, 8};
    const float hRange[]   = {0.f, 180.f};
    const float sRange[]   = {0.f, 256.f};
    const float* ranges[]  = {hRange, sRange};

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 2, histSize, ranges);
    cv::Mat flat = hist.reshape(1, 1);        // 1 x 128, CV_32F
    flat.convertTo(flat, CV_32F);
    cv::normalize(flat, flat, 1.0, 0.0, cv::NORM_L2);
    return flat.clone();
}

ImageFeature FeatureExtractor::extract(const cv::Mat& bgr, const std::string& path) {
    ImageFeature f;
    f.path       = path;
    f.size       = bgr.size();
    f.globalHist = colorHistogram(bgr);
    f.classVec.assign(detector_.classNames().size(), 0.f);
    f.gridVec.assign(kGrid * kGrid, 0.f);

    const cv::Rect imageRect(0, 0, bgr.cols, bgr.rows);
    const float imageArea = static_cast<float>(bgr.cols) * bgr.rows;
    const float cellW = static_cast<float>(bgr.cols) / kGrid;
    const float cellH = static_cast<float>(bgr.rows) / kGrid;

    for (const auto& det : detector_.detect(bgr)) {
        const cv::Rect roi = det.box & imageRect;
        if (roi.area() < 4) continue;

        ObjectFeature o;
        o.det     = det;
        o.hist    = colorHistogram(bgr(roi));
        o.aspect  = static_cast<float>(roi.width) / roi.height;
        o.relArea = roi.area() / imageArea;

        f.classVec[det.classId] += det.confidence;

        for (int gy = 0; gy < kGrid; ++gy) {
            for (int gx = 0; gx < kGrid; ++gx) {
                cv::Rect cell(static_cast<int>(gx * cellW), static_cast<int>(gy * cellH),
                              static_cast<int>(cellW), static_cast<int>(cellH));
                const float overlap = static_cast<float>((roi & cell).area());
                f.gridVec[gy * kGrid + gx] += det.confidence * overlap / std::max(1, cell.area());
            }
        }
        f.objects.push_back(std::move(o));
    }
    return f;
}

// ------------------------------------------------------------- similarity --

float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.f;
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na < 1e-12 || nb < 1e-12) return 0.f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

float cosineSimilarity(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty() || a.total() != b.total()) return 0.f;
    const double na = cv::norm(a), nb = cv::norm(b);
    if (na < 1e-12 || nb < 1e-12) return 0.f;
    return static_cast<float>(a.dot(b) / (na * nb));
}

float iou(const cv::Rect& a, const cv::Rect& b) {
    const float inter = static_cast<float>((a & b).area());
    const float uni   = static_cast<float>(a.area() + b.area()) - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

float objectSimilarity(const ObjectFeature& a, const ObjectFeature& b,
                       const SimilarityWeights& w) {
    const float appearance = std::clamp(cosineSimilarity(a.hist, b.hist), 0.f, 1.f);
    const float sameClass  = (a.det.classId == b.det.classId) ? 1.f : 0.f;
    const float shape      = std::min(a.aspect, b.aspect) / std::max(a.aspect, b.aspect);

    const float wSum = w.objAppearance + w.objClass + w.objShape;
    return (w.objAppearance * appearance + w.objClass * sameClass + w.objShape * shape) / wSum;
}

ScoreBreakdown imageSimilarity(const ImageFeature& q, const ImageFeature& c,
                               const SimilarityWeights& w) {
    ScoreBreakdown s;

    // 1) Semantic: do both images contain the same kinds of objects?
    s.semantic = std::clamp(cosineSimilarity(q.classVec, c.classVec), 0.f, 1.f);

    // 2) Appearance: for each query object find its best same-class partner.
    //    Falls back to whole-image colour similarity when nothing was detected.
    if (q.objects.empty()) {
        s.appearance = std::clamp(cosineSimilarity(q.globalHist, c.globalHist), 0.f, 1.f);
    } else {
        double num = 0, den = 0;
        for (const auto& qo : q.objects) {
            float best = 0.f;
            for (const auto& co : c.objects) {
                if (co.det.classId != qo.det.classId) continue;
                best = std::max(best, std::clamp(cosineSimilarity(qo.hist, co.hist), 0.f, 1.f));
            }
            const double weight = qo.det.confidence * std::sqrt(std::max(qo.relArea, 1e-4f));
            num += weight * best;
            den += weight;
        }
        s.appearance = den > 0 ? static_cast<float>(num / den) : 0.f;
    }

    // 3) Layout: similarity of where objects sit in the frame.
    s.layout = std::clamp(cosineSimilarity(q.gridVec, c.gridVec), 0.f, 1.f);

    const float wSum = w.semantic + w.appearance + w.layout;
    s.total = (w.semantic * s.semantic + w.appearance * s.appearance + w.layout * s.layout) / wSum;
    return s;
}

// ---------------------------------------------------------------- ranking --

std::vector<RankedImage> rankImages(const ImageFeature& query,
                                    const std::vector<ImageFeature>& gallery,
                                    int topK, const SimilarityWeights& w) {
    std::vector<RankedImage> out;
    out.reserve(gallery.size());
    for (const auto& g : gallery) {
        if (g.path == query.path) continue;           // skip the query itself
        out.push_back({g.path, imageSimilarity(query, g, w)});
    }
    std::sort(out.begin(), out.end(), [](const RankedImage& a, const RankedImage& b) {
        return a.score.total > b.score.total;
    });
    if (topK > 0 && static_cast<int>(out.size()) > topK) out.resize(topK);
    return out;
}

std::vector<RankedObject> rankObjects(const ObjectFeature& query,
                                      const std::vector<ImageFeature>& gallery,
                                      int topK, const SimilarityWeights& w) {
    std::vector<RankedObject> out;
    for (const auto& g : gallery) {
        for (const auto& o : g.objects) {
            // Detector confidence nudges ties toward more reliable detections.
            const float s = objectSimilarity(query, o, w) * (0.9f + 0.1f * o.det.confidence);
            out.push_back({g.path, o.det, s});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const RankedObject& a, const RankedObject& b) { return a.score > b.score; });
    if (topK > 0 && static_cast<int>(out.size()) > topK) out.resize(topK);
    return out;
}

}  // namespace odi
