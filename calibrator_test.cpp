#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <NvInfer.h>
using nvinfer1::Dims;
#include "csrc/calibrator.h"

int main() {
    const char* bad_file = "calibrator_test_bad_image.txt";
    {
        std::ofstream f(bad_file);
        f << "not an image";
    }

    Dims d;
    d.nbDims = 4;
    d.d[0] = 1;
    d.d[1] = 3;
    d.d[2] = 224;
    d.d[3] = 224;

    std::vector<std::string> images = {bad_file};
    ImageStream stream(1, d, images);

    // imread on a text file returns an empty Mat, so next() should fail.
    if (stream.next()) {
        return 1;
    }

