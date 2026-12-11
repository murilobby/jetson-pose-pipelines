#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include "nvdsinfer_custom_impl.h"
extern "C" bool NvDsInferParseRTDETR(std::vector<NvDsInferLayerInfo> const&, NvDsInferNetworkInfo const&, NvDsInferParseDetectionParams const&, std::vector<NvDsInferParseObjectInfo>&);
extern "C" bool NvDsInferParseRTDETRPose(std::vector<NvDsInferLayerInfo> const&, NvDsInferNetworkInfo const&, NvDsInferParseDetectionParams const&, std::vector<NvDsInferParseObjectInfo>&);
extern "C" bool NvDsInferParseRFDETR(std::vector<NvDsInferLayerInfo> const&, NvDsInferNetworkInfo const&, NvDsInferParseDetectionParams const&, std::vector<NvDsInferParseObjectInfo>&);
extern "C" bool NvDsInferParseRFDETRPoseTop1(std::vector<NvDsInferLayerInfo> const&, NvDsInferNetworkInfo const&, NvDsInferParseDetectionParams const&, std::vector<NvDsInferParseObjectInfo>&);
extern "C" bool NvDsInferParseRTDETRPoseTop1(std::vector<NvDsInferLayerInfo> const&, NvDsInferNetworkInfo const&, NvDsInferParseDetectionParams const&, std::vector<NvDsInferParseObjectInfo>&);
static bool perto(float a, float b) { return std::fabs(a - b) < 1e-3f; }
int main() {
  // 3 consultas, 2 classes: q0 pessoa forte, q1 só classe 1, q2 pessoa fraca
  float logits[6] = {2.0f, -5.0f, -5.0f, 3.0f, -2.0f, 0.0f};
  float boxes[12] = {0.5f, 0.5f, 0.25f, 0.5f, 0.1f, 0.1f, 0.1f, 0.1f, 0.2f, 0.2f, 0.1f, 0.1f};
  NvDsInferLayerInfo L{}; L.dataType = FLOAT; L.inferDims.numDims = 2; L.inferDims.d[0] = 3; L.inferDims.d[1] = 2; L.layerName = "logits"; L.buffer = logits;
  NvDsInferLayerInfo B{}; B.dataType = FLOAT; B.inferDims.numDims = 2; B.inferDims.d[0] = 3; B.inferDims.d[1] = 4; B.layerName = "pred_boxes"; B.buffer = boxes;
  NvDsInferNetworkInfo rede{640, 640, 3};
  NvDsInferParseDetectionParams p{}; p.perClassPreclusterThreshold = {0.25f};
  std::vector<NvDsInferParseObjectInfo> o;
  assert(NvDsInferParseRTDETR({B, L}, rede, p, o));  // ordem das camadas não importa
  assert(o.size() == 1);  // q1 é de outra classe; q2: sigmoide(-2) = 0,12 < 0,25
  assert(perto(o[0].detectionConfidence, 1.0f / (1.0f + std::exp(-2.0f))));
  assert(perto(o[0].left, 240) && perto(o[0].top, 160) && perto(o[0].width, 160) && perto(o[0].height, 320));
  o.clear();
  assert(NvDsInferParseRTDETRPose({L, B}, rede, p, o));
  // 160×320: w (160) < 0,75 × 320 = 240 -> w = 240; × 1,25 -> 300 × 400, mesmo centro (320, 320)
  assert(perto(o[0].width, 300) && perto(o[0].height, 400) && perto(o[0].left, 170) && perto(o[0].top, 120));
  // FP16: 2,0 = 0x4000, -5 = 0xC500, 0,5 = 0x3800, 0,25 = 0x3400, 0,1 ≈ 0x2E66, 0,2 ≈ 0x3266
  uint16_t lh[6] = {0x4000, 0xC500, 0xC500, 0x4200, 0xC000, 0x0000};
  uint16_t bh[12] = {0x3800, 0x3800, 0x3400, 0x3800, 0x2E66, 0x2E66, 0x2E66, 0x2E66, 0x3266, 0x3266, 0x2E66, 0x2E66};
  L.dataType = HALF; L.buffer = lh; B.dataType = HALF; B.buffer = bh; o.clear();
  assert(NvDsInferParseRTDETR({L, B}, rede, p, o) && o.size() == 1 && perto(o[0].width, 160) && perto(o[0].left, 240));
  NvDsInferLayerInfo X = L; X.layerName = "outra"; o.clear();
  assert(!NvDsInferParseRTDETR({X, B}, rede, p, o));  // sem logits: falha
  // top-1: q2 pessoa com sigmoide(0) = 0,5 > 0,25 -> 2 caixas na Pose; a Top1 fica só com q0 (0,88)
  float logits2[6] = {2.0f, -5.0f, -5.0f, 3.0f, 0.0f, 0.0f};
  L.dataType = FLOAT; L.buffer = logits2; B.dataType = FLOAT; B.buffer = boxes; o.clear();
  assert(NvDsInferParseRTDETRPose({L, B}, rede, p, o) && o.size() == 2);
  o.clear();
  assert(NvDsInferParseRTDETRPoseTop1({L, B}, rede, p, o) && o.size() == 1);
  assert(perto(o[0].detectionConfidence, 1.0f / (1.0f + std::exp(-2.0f))) && perto(o[0].width, 300) && perto(o[0].left, 170));
  logits2[0] = -5.0f; logits2[4] = -5.0f; o.clear();
  assert(NvDsInferParseRTDETRPoseTop1({L, B}, rede, p, o) && o.empty());  // nenhuma pessoa acima do limiar
  // RF-DETR: pessoa na classe 1. Com logits {2, -5 | -5, 3 | -5, -5}: só q1 tem a classe 1 acima do limiar (sigmoide(3) = 0,95)
  float logits3[6] = {2.0f, -5.0f, -5.0f, 3.0f, -5.0f, -5.0f};
  L.buffer = logits3; o.clear();
  assert(NvDsInferParseRFDETRPoseTop1({L, B}, rede, p, o) && o.size() == 1);
  assert(perto(o[0].detectionConfidence, 1.0f / (1.0f + std::exp(-3.0f))));
  o.clear();  // RF-DETR cru: q1 (classe 1) com a caixa do modelo, sem ampliar: (0,1; 0,1; 0,1; 0,1) × 640
  assert(NvDsInferParseRFDETR({L, B}, rede, p, o) && o.size() == 1 && perto(o[0].width, 64) && perto(o[0].left, 32));
  std::puts("parser ok");
}
