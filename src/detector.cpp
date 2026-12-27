#include "detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>

namespace odi {

std::vector<std::string> loadClassNames(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open class names file: " + path);
    std::vector<std::string> names;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

YoloDetector::YoloDetector(const std::string& onnxPath,
                           std::vector<std::string> classNames,
                           int inputSize, float confThreshold,
                           float nmsThreshold, bool useCuda)
    : classNames_(std::move(classNames)),
      inputSize_(inputSize),
      confThreshold_(confThreshold),
      nmsThreshold_(nmsThreshold) {
    net_ = cv::dnn::readNetFromONNX(onnxPath);
    if (net_.empty()) throw std::runtime_error("Failed to load ONNX model: " + onnxPath);
    if (useCuda) {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    } else {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
}

// Resize keeping aspect ratio and pad to a square canvas (value 114, as in YOLO training).
cv::Mat YoloDetector::letterbox(const cv::Mat& img, float& scale, int& padX, int& padY) const {
    scale = std::min(static_cast<float>(inputSize_) / img.cols,
                     static_cast<float>(inputSize_) / img.rows);
    const int nw = std::max(1, static_cast<int>(std::round(img.cols * scale)));
    const int nh = std::max(1, static_cast<int>(std::round(img.rows * scale)));
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

    padX = (inputSize_ - nw) / 2;
    padY = (inputSize_ - nh) / 2;
    cv::Mat canvas(inputSize_, inputSize_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(padX, padY, nw, nh)));
    return canvas;
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& bgr) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);

    float scale = 1.f;
    int padX = 0, padY = 0;
    cv::Mat input = letterbox(bgr, scale, padX, padY);

    cv::Mat blob = cv::dnn::blobFromImage(input, 1.0 / 255.0,
                                          cv::Size(inputSize_, inputSize_),
                                          cv::Scalar(), /*swapRB=*/true, /*crop=*/false);
    net_.setInput(blob);
    std::vector<cv::Mat> outs;
    net_.forward(outs, net_.getUnconnectedOutLayersNames());
    if (outs.empty()) return {};

    const cv::Mat& out = outs[0];
    CV_Assert(out.dims == 3 && out.type() == CV_32F);

    const int d1 = out.size[1], d2 = out.size[2];
    const int nc = static_cast<int>(classNames_.size());
    cv::Mat m(d1, d2, CV_32F, const_cast<float*>(out.ptr<float>()));

    // YOLOv8/11: [1, 4+nc, N] -> transpose to N x (4+nc)   (no objectness)
    // YOLOv5   : [1, N, 5+nc]                              (objectness at index 4)
    cv::Mat rows;
    bool hasObjectness = false;
    if (d1 == nc + 4)      { cv::transpose(m, rows); }
    else if (d2 == nc + 4) { rows = m; }
    else if (d2 == nc + 5) { rows = m; hasObjectness = true; }
    else throw std::runtime_error("Model output shape does not match class list size");

    const int clsOffset = hasObjectness ? 5 : 4;
    std::vector<cv::Rect> boxes;
    std::vector<float>    scores;
    std::vector<int>      ids;

    for (int i = 0; i < rows.rows; ++i) {
        const float* p = rows.ptr<float>(i);
        cv::Mat clsScores(1, nc, CV_32F, const_cast<float*>(p + clsOffset));
        cv::Point maxLoc;
        double maxVal = 0;
        cv::minMaxLoc(clsScores, nullptr, &maxVal, nullptr, &maxLoc);
        const float score = hasObjectness ? p[4] * static_cast<float>(maxVal)
                                          : static_cast<float>(maxVal);
        if (score < confThreshold_) continue;

        const float cx = p[0], cy = p[1], w = p[2], h = p[3];
        int x1 = static_cast<int>((cx - w / 2 - padX) / scale);
        int y1 = static_cast<int>((cy - h / 2 - padY) / scale);
        int x2 = static_cast<int>((cx + w / 2 - padX) / scale);
        int y2 = static_cast<int>((cy + h / 2 - padY) / scale);
        x1 = std::clamp(x1, 0, bgr.cols - 1);
        y1 = std::clamp(y1, 0, bgr.rows - 1);
        x2 = std::clamp(x2, 0, bgr.cols - 1);
        y2 = std::clamp(y2, 0, bgr.rows - 1);
        if (x2 - x1 < 2 || y2 - y1 < 2) continue;

        boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
        scores.push_back(score);
        ids.push_back(maxLoc.x);
    }

    // Per-class NMS (portable: NMSBoxesBatched only exists in OpenCV >= 4.7).
    std::map<int, std::vector<int>> byClass;
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) byClass[ids[i]].push_back(i);

    std::vector<int> keep;
    for (const auto& [cls, idxs] : byClass) {
        std::vector<cv::Rect> b;
        std::vector<float>    s;
        for (int i : idxs) { b.push_back(boxes[i]); s.push_back(scores[i]); }
        std::vector<int> kept;
        cv::dnn::NMSBoxes(b, s, confThreshold_, nmsThreshold_, kept);
        for (int k : kept) keep.push_back(idxs[k]);
    }

    std::vector<Detection> dets;
    dets.reserve(keep.size());
    for (int k : keep) {
        Detection d;
        d.classId    = ids[k];
        d.label      = classNames_[ids[k]];
        d.confidence = scores[k];
        d.box        = boxes[k];
        dets.push_back(std::move(d));
    }
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });
    return dets;
}

void drawDetections(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        cv::RNG rng(d.classId * 7919 + 13);
        cv::Scalar color(rng.uniform(64, 255), rng.uniform(64, 255), rng.uniform(64, 255));
        cv::rectangle(image, d.box, color, 2);

        char text[96];
        std::snprintf(text, sizeof(text), "%s %.0f%%", d.label.c_str(), d.confidence * 100.f);
        int baseline = 0;
        cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Point org(d.box.x, std::max(d.box.y, ts.height + 4));
        cv::rectangle(image, cv::Rect(org.x, org.y - ts.height - 4, ts.width + 4, ts.height + 6),
                      color, cv::FILLED);
        cv::putText(image, text, cv::Point(org.x + 2, org.y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

}  // namespace odi
