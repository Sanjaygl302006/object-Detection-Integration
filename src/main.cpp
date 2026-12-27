#include "detector.hpp"
#include "similarity.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

namespace fs = std::filesystem;
using namespace odi;

namespace {

void usage() {
    std::cout <<
R"(Object Detection Integration  (C++ / OpenCV / YOLO)

Usage:
  odi detect  --model M.onnx --classes coco.names --image img.jpg [--out out.jpg]
  odi rank    --model M.onnx --classes coco.names --query q.jpg --gallery DIR [--top 5]
  odi object  --model M.onnx --classes coco.names --query q.jpg --gallery DIR
              [--obj 0] [--top 10]

Common options:
  --conf 0.25    confidence threshold
  --nms  0.45    NMS IoU threshold
  --size 640     network input size
  --cuda         use the OpenCV CUDA backend

Modes:
  detect  run YOLO on one image, print and save the annotated result
  rank    rank gallery images by similarity to the query image
  object  take detection #obj from the query image and rank similar objects
          across the gallery
)";
}

std::map<std::string, std::string> parseArgs(int argc, char** argv, int start) {
    std::map<std::string, std::string> a;
    for (int i = start; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) continue;
        k = k.substr(2);
        if (k == "cuda") { a[k] = "1"; continue; }
        if (i + 1 < argc) a[k] = argv[++i];
    }
    return a;
}

std::vector<std::string> listImages(const std::string& dir) {
    static const std::vector<std::string> exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"};
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (std::find(exts.begin(), exts.end(), ext) != exts.end()) files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::vector<ImageFeature> buildGallery(FeatureExtractor& fx, const std::string& dir) {
    std::vector<ImageFeature> gallery;
    for (const auto& p : listImages(dir)) {
        cv::Mat img = cv::imread(p);
        if (img.empty()) { std::cerr << "skip (unreadable): " << p << "\n"; continue; }
        gallery.push_back(fx.extract(img, p));
        std::cout << "  indexed " << p << "  (" << gallery.back().objects.size() << " objects)\n";
    }
    return gallery;
}

std::string get(const std::map<std::string, std::string>& a, const std::string& k,
                const std::string& def = "") {
    auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) { usage(); return 1; }
    const std::string mode = argv[1];
    auto args = parseArgs(argc, argv, 2);

    if (get(args, "model").empty() || get(args, "classes").empty()) { usage(); return 1; }

    YoloDetector detector(get(args, "model"), loadClassNames(get(args, "classes")),
                          std::stoi(get(args, "size", "640")),
                          std::stof(get(args, "conf", "0.25")),
                          std::stof(get(args, "nms", "0.45")),
                          args.count("cuda") > 0);
    FeatureExtractor fx(detector);

    std::cout << std::fixed << std::setprecision(3);

    if (mode == "detect") {
        cv::Mat img = cv::imread(get(args, "image"));
        if (img.empty()) { std::cerr << "Cannot read image\n"; return 1; }
        auto dets = detector.detect(img);
        for (const auto& d : dets)
            std::cout << std::setw(14) << d.label << "  conf=" << d.confidence
                      << "  box=" << d.box << "\n";
        drawDetections(img, dets);
        const std::string out = get(args, "out", "result.jpg");
        cv::imwrite(out, img);
        std::cout << dets.size() << " detections -> " << out << "\n";

    } else if (mode == "rank") {
        cv::Mat qimg = cv::imread(get(args, "query"));
        if (qimg.empty()) { std::cerr << "Cannot read query image\n"; return 1; }
        ImageFeature q = fx.extract(qimg, get(args, "query"));
        std::cout << "Query has " << q.objects.size() << " objects. Indexing gallery...\n";
        auto gallery = buildGallery(fx, get(args, "gallery"));

        auto ranked = rankImages(q, gallery, std::stoi(get(args, "top", "5")));
        std::cout << "\nRank  Total  Sem    App    Layout  Image\n";
        int r = 1;
        for (const auto& x : ranked)
            std::cout << std::setw(4) << r++ << "  " << x.score.total << "  " << x.score.semantic
                      << "  " << x.score.appearance << "  " << x.score.layout << "   "
                      << x.path << "\n";

    } else if (mode == "object") {
        cv::Mat qimg = cv::imread(get(args, "query"));
        if (qimg.empty()) { std::cerr << "Cannot read query image\n"; return 1; }
        ImageFeature q = fx.extract(qimg, get(args, "query"));
        const size_t idx = static_cast<size_t>(std::stoi(get(args, "obj", "0")));
        if (idx >= q.objects.size()) { std::cerr << "Query has only " << q.objects.size() << " objects\n"; return 1; }
        const auto& qo = q.objects[idx];
        std::cout << "Query object: " << qo.det.label << " (conf " << qo.det.confidence << ")\n";

        auto gallery = buildGallery(fx, get(args, "gallery"));
        // Do not match the query image's own objects.
        gallery.erase(std::remove_if(gallery.begin(), gallery.end(),
                      [&](const ImageFeature& g) { return g.path == q.path; }), gallery.end());

        auto ranked = rankObjects(qo, gallery, std::stoi(get(args, "top", "10")));
        std::cout << "\nRank  Score  Label           Conf   Image\n";
        int r = 1;
        for (const auto& x : ranked)
            std::cout << std::setw(4) << r++ << "  " << x.score << "  " << std::setw(14)
                      << std::left << x.det.label << std::right << "  " << x.det.confidence
                      << "  " << x.path << "\n";
    } else {
        usage();
        return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
}
