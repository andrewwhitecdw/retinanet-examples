#include <gtest/gtest.h>
#include <NvInfer.h>
#include <cstring>
#include "csrc/plugins/NMSRotatePlugin.h"

using namespace nvinfer1;
using namespace odtk;

static void fillDesc(PluginTensorDesc& desc, int batch, int count) {
  std::memset(&desc, 0, sizeof(desc));
  desc.dims.nbDims = 2;
  desc.dims.d[0] = batch;
  desc.dims.d[1] = count;
}

TEST(NMSRotatePlugin, WorkspaceSizeReflectsCurrentBatch) {
  constexpr size_t count = 100;
  NMSRotatePlugin plugin(0.5f, 100, count);

  PluginTensorDesc inputs[3];
  PluginTensorDesc outputs[3];
  fillDesc(inputs[0], 1, count);
  fillDesc(inputs[1], 1, count * 6);
  fillDesc(inputs[2], 1, count);
  std::memset(outputs, 0, sizeof(outputs));

  size_t small = plugin.getWorkspaceSize(inputs, 3, outputs, 3);

  fillDesc(inputs[0], 8, count);
  fillDesc(inputs[1], 8, count * 6);
  fillDesc(inputs[2], 8, count);
  size_t large = plugin.getWorkspaceSize(inputs, 3, outputs, 3);

  EXPECT_GT(large, small);

  fillDesc(inputs[0], 1, count);
  fillDesc(inputs[1], 1, count * 6);
  fillDesc(inputs[2], 1, count);
  size_t again = plugin.getWorkspaceSize(inputs, 3, outputs, 3);
  EXPECT_EQ(again, small);
}
