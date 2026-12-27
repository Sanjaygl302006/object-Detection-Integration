#pragma once
#include "detector.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace odi {

// ---------------------------------------------------------------- features --

struct ObjectFeature {
    Detection det;
    cv::Mat   hist;       // 1 x D, L2-normalised HSV histogram of the cropped object
    float     aspect  = 1.f;   // width / height
    float     relArea = 0.f;   // box area / image area
};

struct ImageFeature {
    std::string                path;
    cv::Size                   size;
    std::vector<ObjectFeature> objects;
    std::vector<float>         classVec;   // sum of confidences per class
    std::vector<float>         gridVec;    // spatial occupancy (kGrid x kGrid)
    cv::Mat                    globalHist; // HSV histogram of the whole image
};

constexpr int kGrid = 3;

// Runs YOLO on an image and turns the detections into comparable features.
class FeatureExtractor {
public:
    explicit FeatureExtractor(YoloDetector& detector) : detector_(detector) {}
    ImageFeature extract(const cv::Mat& bgr, const std::string& path = "");

private:
    YoloDetector& detector_;
};

cv::Mat colorHistogram(const cv::Mat& bgr);   // 16x8 Hue/Saturation, L2-normalised, 1 x 128

// -------------------------------------------------------------- similarity --

struct SimilarityWeights {
    // image <-> image
    float semantic   = 0.50f;   // which classes (and how confidently) appear
    float appearance = 0.30f;   // colour similarity of matching objects
    float layout     = 0.20f;   // where objects are located
    // object <-> object
    float objAppearance = 0.60f;
    float objClass      = 0.25f;
    float objShape      = 0.15f;
};

struct ScoreBreakdown {
    float total      = 0.f;
    float semantic   = 0.f;
    float appearance = 0.f;
    float layout     = 0.f;
};

float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);
float cosineSimilarity(const cv::Mat& a, const cv::Mat& b);
float iou(const cv::Rect& a, const cv::Rect& b);

float objectSimilarity(const ObjectFeature& a, const ObjectFeature& b,
                       const SimilarityWeights& w = {});

ScoreBreakdown imageSimilarity(const ImageFeature& query, const ImageFeature& candidate,
                               const SimilarityWeights& w = {});

// ----------------------------------------------------------------- ranking --

struct RankedImage {
    std::string    path;
    ScoreBreakdown score;
};

struct RankedObject {
    std::string path;
    Detection   det;
    float       score = 0.f;
};

// Sorted by descending score; topK <= 0 returns everything.
std::vector<RankedImage>  rankImages (const ImageFeature& query,
                                      const std::vector<ImageFeature>& gallery,
                                      int topK = 5, const SimilarityWeights& w = {});

std::vector<RankedObject> rankObjects(const ObjectFeature& query,
                                      const std::vector<ImageFeature>& gallery,
                                      int topK = 10, const SimilarityWeights& w = {});

}  // namespace odi
