#pragma once
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

namespace odi {

struct Detection {
    int         classId    = -1;
    std::string label;
    float       confidence = 0.f;
    cv::Rect    box;            // in original image coordinates
};

// Reads one class name per line.
std::vector<std::string> loadClassNames(const std::string& path);

// YOLO (v5 / v8 / v11 style ONNX export) detector built on cv::dnn.
class YoloDetector {
public:
    YoloDetector(const std::string& onnxPath,
                 std::vector<std::string> classNames,
                 int   inputSize = 640,
                 float confThreshold = 0.25f,
                 float nmsThreshold  = 0.45f,
                 bool  useCuda = false);

    std::vector<Detection> detect(const cv::Mat& bgr);

    const std::vector<std::string>& classNames() const { return classNames_; }

private:
    cv::Mat letterbox(const cv::Mat& img, float& scale, int& padX, int& padY) const;

    cv::dnn::Net             net_;
    std::vector<std::string> classNames_;
    int   inputSize_;
    float confThreshold_;
    float nmsThreshold_;
};

void drawDetections(cv::Mat& image, const std::vector<Detection>& dets);

}  // namespace odi
