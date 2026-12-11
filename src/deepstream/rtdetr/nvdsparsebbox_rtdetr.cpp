// Parser do nvinfer (DeepStream 7.1) para detectores da família DETR exportados da biblioteca Transformers (RT-DETR,
// RT-DETRv2, D-FINE e RF-DETR do onnx-community): saídas logits [300, C] (antes da sigmoide) e pred_boxes [300, 4]
// (cx, cy, w, h normalizados de 0 a 1), em FP32 ou FP16. Sem NMS: cada consulta já é um objeto. Só a pessoa sai, com classId 0.
// NvDsInferParseRTDETR: caixa como sai do modelo (pessoa = classe 0). NvDsInferParseRTDETRPose: caixa ampliada como no
// pré-processamento do ViTPose (proporção 3:4 de 192×256 e margem de 1,25), para o nvinfer secundário recortar a mesma região.
// NvDsInferParseRTDETRPoseTop1: como a Pose, mas só a caixa de maior confiança (uma pessoa por câmera; com pesos COCO o D-FINE-N
// solta ~13 caixas por frame acima de 0,25 e o ViTPose rodaria em todas). NvDsInferParseRFDETRPoseTop1: igual, para o RF-DETR
// (91 classes nos ids do COCO: pessoa = classe 1). NvDsInferParseRFDETR: caixa como sai do modelo, todas, classe 1 (avaliação
// só do detector).
// Coordenadas na entrada da rede (o nvinfer converte para o frame; maintain-aspect-ratio=0).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "nvdsinfer_custom_impl.h"

namespace {

float meio_para_float(uint16_t h) {  // IEEE 754 meia precisão -> float
  uint32_t sinal = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, f;
  if (exp == 0) {
    if (mant == 0) {
      f = sinal;
    } else {  // subnormal
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      f = sinal | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
  } else if (exp == 0x1F) {
    f = sinal | 0x7F800000u | (mant << 13);
  } else {
    f = sinal | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float r;
  std::memcpy(&r, &f, sizeof r);
  return r;
}

float valor(const NvDsInferLayerInfo& c, size_t i) {
  if (c.dataType == HALF) return meio_para_float(static_cast<const uint16_t*>(c.buffer)[i]);
  return static_cast<const float*>(c.buffer)[i];
}

const NvDsInferLayerInfo* camada(const std::vector<NvDsInferLayerInfo>& saidas, const char* nome) {
  for (const auto& c : saidas)
    if (c.layerName && std::strcmp(c.layerName, nome) == 0) return &c;
  return nullptr;
}

bool parse(const std::vector<NvDsInferLayerInfo>& saidas, const NvDsInferNetworkInfo& rede,
           const NvDsInferParseDetectionParams& params, std::vector<NvDsInferParseObjectInfo>& objetos, bool pose,
           bool so_a_melhor = false, unsigned classe = 0) {
  const NvDsInferLayerInfo* logits = camada(saidas, "logits");
  const NvDsInferLayerInfo* caixas = camada(saidas, "pred_boxes");
  if (!logits || !caixas || logits->inferDims.numDims < 2 || caixas->inferDims.numDims < 2) return false;
  const unsigned nd = logits->inferDims.numDims;
  const unsigned consultas = logits->inferDims.d[nd - 2], classes = logits->inferDims.d[nd - 1];
  if (caixas->inferDims.d[caixas->inferDims.numDims - 2] != consultas || classes <= classe) return false;
  const float limiar = params.perClassPreclusterThreshold.empty() ? 0.25f : params.perClassPreclusterThreshold[0];
  const float W = rede.width, H = rede.height, proporcao = 192.0f / 256.0f, margem = 1.25f;
  const size_t inicio = objetos.size();
  for (unsigned q = 0; q < consultas; ++q) {
    const float conf = 1.0f / (1.0f + std::exp(-valor(*logits, static_cast<size_t>(q) * classes + classe)));
    if (conf < limiar) continue;
    float cx = valor(*caixas, q * 4u) * W, cy = valor(*caixas, q * 4u + 1) * H;
    float w = valor(*caixas, q * 4u + 2) * W, h = valor(*caixas, q * 4u + 3) * H;
    if (pose) {  // box -> centro e escala do ViTPose (mmpose/Transformers): fixa a proporção e amplia
      if (w > proporcao * h) h = w / proporcao; else w = h * proporcao;
      w *= margem;
      h *= margem;
    }
    NvDsInferParseObjectInfo o{};
    o.classId = 0;
    o.left = cx - w / 2;
    o.top = cy - h / 2;
    o.width = w;
    o.height = h;
    o.detectionConfidence = conf;
    objetos.push_back(o);
  }
  if (so_a_melhor && objetos.size() > inicio + 1) {
    size_t melhor = inicio;
    for (size_t i = inicio + 1; i < objetos.size(); ++i)
      if (objetos[i].detectionConfidence > objetos[melhor].detectionConfidence) melhor = i;
    const NvDsInferParseObjectInfo o = objetos[melhor];
    objetos.resize(inicio);
    objetos.push_back(o);
  }
  return true;
}

}  // namespace

extern "C" bool NvDsInferParseRTDETR(std::vector<NvDsInferLayerInfo> const& saidas, NvDsInferNetworkInfo const& rede,
                                     NvDsInferParseDetectionParams const& params,
                                     std::vector<NvDsInferParseObjectInfo>& objetos) {
  return parse(saidas, rede, params, objetos, false);
}

extern "C" bool NvDsInferParseRTDETRPose(std::vector<NvDsInferLayerInfo> const& saidas, NvDsInferNetworkInfo const& rede,
                                         NvDsInferParseDetectionParams const& params,
                                         std::vector<NvDsInferParseObjectInfo>& objetos) {
  return parse(saidas, rede, params, objetos, true);
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseRTDETR);
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseRTDETRPose);

extern "C" bool NvDsInferParseRTDETRPoseTop1(std::vector<NvDsInferLayerInfo> const& saidas, NvDsInferNetworkInfo const& rede,
                                             NvDsInferParseDetectionParams const& params,
                                             std::vector<NvDsInferParseObjectInfo>& objetos) {
  return parse(saidas, rede, params, objetos, true, true);
}

extern "C" bool NvDsInferParseRFDETRPoseTop1(std::vector<NvDsInferLayerInfo> const& saidas, NvDsInferNetworkInfo const& rede,
                                             NvDsInferParseDetectionParams const& params,
                                             std::vector<NvDsInferParseObjectInfo>& objetos) {
  return parse(saidas, rede, params, objetos, true, true, 1);
}

extern "C" bool NvDsInferParseRFDETR(std::vector<NvDsInferLayerInfo> const& saidas, NvDsInferNetworkInfo const& rede,
                                     NvDsInferParseDetectionParams const& params,
                                     std::vector<NvDsInferParseObjectInfo>& objetos) {
  return parse(saidas, rede, params, objetos, false, false, 1);
}
