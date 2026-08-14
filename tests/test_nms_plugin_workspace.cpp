#include <gtest/gtest.h>

#include "csrc/plugins/NMSPlugin.h"

using namespace nvinfer1;
using namespace odtk;

TEST(NMSPlugin, WorkspaceSizeScalesWithBatch) {
  // Use the count-aware constructor so _count is defined.
  NMSPlugin plugin(0.5f, 100, 1000);

  PluginTensorDesc desc{};
  desc.type = DataType::kFLOAT;
  desc.format = PluginFormat::kLINEAR;
  desc.dims.nbDims = 4;
  desc.dims.d[0] = 1;  // batch
  desc.dims.d[1] = 1000;
  desc.dims.d[2] = 1;
  desc.dims.d[3] = 1;

  const size_t ws1 = plugin.getWorkspaceSize(&desc, 3, &desc, 3);

  desc.dims.d[0] = 8;
  const size_t ws8 = plugin.getWorkspaceSize(&desc, 3, &desc, 3);

  EXPECT_GT(ws8, ws1) << "Workspace must grow with batch size";
