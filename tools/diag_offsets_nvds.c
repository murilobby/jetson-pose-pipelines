/* Diagnóstico: posição (offsetof) e tamanho dos campos dos metadados do DeepStream 7.1 de frame (PTS da captura) e poses,
 * que src/jetpose/capture/nvds_meta.py lê por ctypes. Compila com os cabeçalhos instalados; não grava nada.
 * Uso, na Jetson:
 *   I=/opt/nvidia/deepstream/deepstream/sources/includes
 *   gcc -x c tools/diag_offsets_nvds.c $(pkg-config --cflags glib-2.0) -I$I -o /tmp/diag && /tmp/diag; rm -f /tmp/diag
 */
#include <stddef.h>
#include <stdio.h>
#include "nvdsmeta.h"

#define O(t, c) printf("%s.%s %zu\n", #t, #c, offsetof(t, c))
#define S(t) printf("sizeof %s %zu\n", #t, sizeof(t))

int main(void) {
  O(GList, data); O(GList, next);
  O(NvDsBatchMeta, max_frames_in_batch); O(NvDsBatchMeta, num_frames_in_batch);
  O(NvDsBatchMeta, frame_meta_list);
  O(NvDsFrameMeta, frame_num); O(NvDsFrameMeta, buf_pts); O(NvDsFrameMeta, ntp_timestamp);
  O(NvDsFrameMeta, source_frame_width); O(NvDsFrameMeta, source_frame_height);
  O(NvDsFrameMeta, num_obj_meta); O(NvDsFrameMeta, obj_meta_list);
  O(NvDsObjectMeta, class_id); O(NvDsObjectMeta, confidence); O(NvDsObjectMeta, rect_params);
  O(NvDsObjectMeta, mask_params);
  O(NvOSD_RectParams, left); O(NvOSD_RectParams, top); O(NvOSD_RectParams, width);
  O(NvOSD_RectParams, height);
  O(NvOSD_MaskParams, data); O(NvOSD_MaskParams, size); O(NvOSD_MaskParams, threshold);
  O(NvOSD_MaskParams, width); O(NvOSD_MaskParams, height);
  S(NvOSD_RectParams); S(NvOSD_MaskParams); S(NvDsObjectMeta); S(NvDsFrameMeta);
  return 0;
}
