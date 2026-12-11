/* Diagnóstico: posição (offsetof) e tamanho dos campos dos metadados do DeepStream 7.1 de tensor (output-tensor-meta=1 no nvinfer secundário do ViTPose),
 * que src/jetpose/capture/nvds_meta.py lê por ctypes. Compila com os cabeçalhos instalados; não grava nada.
 * Uso, na Jetson:
 *   I=/opt/nvidia/deepstream/deepstream/sources/includes
 *   gcc -x c tools/diag_offsets_tensor.c $(pkg-config --cflags glib-2.0 gstreamer-1.0) -I$I -o /tmp/diag && /tmp/diag; rm -f /tmp/diag
 */
#include <stddef.h>
#include <stdio.h>
#include <gst/gst.h>
#include "nvdsmeta.h"
#include "gstnvdsinfer.h"

#define O(t, c) printf("%s.%s %zu\n", #t, #c, offsetof(t, c))
#define S(t) printf("sizeof %s %zu\n", #t, sizeof(t))

int main(void) {
  O(NvDsObjectMeta, obj_user_meta_list); O(NvDsObjectMeta, object_id);
  O(NvDsUserMeta, base_meta); O(NvDsUserMeta, user_meta_data);
  O(NvDsBaseMeta, meta_type);
  printf("NVDSINFER_TENSOR_OUTPUT_META %d\n", (int)NVDSINFER_TENSOR_OUTPUT_META);
  O(NvDsInferTensorMeta, unique_id); O(NvDsInferTensorMeta, num_output_layers);
  O(NvDsInferTensorMeta, output_layers_info); O(NvDsInferTensorMeta, out_buf_ptrs_host);
  O(NvDsInferTensorMeta, out_buf_ptrs_dev); O(NvDsInferTensorMeta, network_info);
  O(NvDsInferLayerInfo, dataType); O(NvDsInferLayerInfo, inferDims); O(NvDsInferLayerInfo, bindingIndex);
  O(NvDsInferLayerInfo, layerName); O(NvDsInferLayerInfo, buffer); O(NvDsInferLayerInfo, isInput);
  O(NvDsInferDims, numDims); O(NvDsInferDims, d); O(NvDsInferDims, numElements);
  printf("FLOAT %d HALF %d INT8 %d INT32 %d\n", FLOAT, HALF, INT8, INT32);
  S(NvDsInferLayerInfo); S(NvDsInferDims); S(NvDsInferTensorMeta); S(NvDsUserMeta); S(NvDsObjectMeta);
  return 0;
}
