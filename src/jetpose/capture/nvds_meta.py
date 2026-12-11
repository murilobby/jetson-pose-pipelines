"""Leitura dos metadados do DeepStream por ctypes (sem pyds): frame (PTS da captura) e poses.

Structs de sources/includes/nvdsmeta.h e nvll_osd_struct.h (DeepStream 7.1), só até os campos usados.
Posições conferidas na Jetson com tools/diag_offsets_nvds.c (offsetof); os testes
travam esses valores.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

BIBLIOTECA = "/opt/nvidia/deepstream/deepstream/lib/libnvdsgst_meta.so"


class BaseMeta(ctypes.Structure):
    _fields_ = [("batch_meta", ctypes.c_void_p), ("meta_type", ctypes.c_int), ("u_context", ctypes.c_void_p),
                ("copy_func", ctypes.c_void_p), ("release_func", ctypes.c_void_p)]


class BatchMeta(ctypes.Structure):
    _fields_ = [("base_meta", BaseMeta), ("max_frames_in_batch", ctypes.c_uint),
                ("num_frames_in_batch", ctypes.c_uint), ("pools", ctypes.c_void_p * 6),
                ("frame_meta_list", ctypes.c_void_p)]


class GList(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("next", ctypes.c_void_p), ("prev", ctypes.c_void_p)]


class FrameMeta(ctypes.Structure):
    _fields_ = [("base_meta", BaseMeta), ("pad_index", ctypes.c_uint), ("batch_id", ctypes.c_uint),
                ("frame_num", ctypes.c_int), ("buf_pts", ctypes.c_uint64), ("ntp_timestamp", ctypes.c_uint64),
                ("source_id", ctypes.c_uint), ("num_surfaces_per_frame", ctypes.c_int),
                ("source_frame_width", ctypes.c_uint), ("source_frame_height", ctypes.c_uint),
                ("surface_type", ctypes.c_uint), ("surface_index", ctypes.c_uint),
                ("num_obj_meta", ctypes.c_uint), ("b_infer_done", ctypes.c_int),
                ("obj_meta_list", ctypes.c_void_p)]


class RectParams(ctypes.Structure):  # NvOSD_RectParams (104 bytes)
    _fields_ = [("left", ctypes.c_float), ("top", ctypes.c_float), ("width", ctypes.c_float),
                ("height", ctypes.c_float), ("_resto", ctypes.c_byte * 88)]


class MaskParams(ctypes.Structure):  # NvOSD_MaskParams (24 bytes)
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_uint), ("threshold", ctypes.c_float),
                ("width", ctypes.c_uint), ("height", ctypes.c_uint)]


class ObjectMeta(ctypes.Structure):  # NvDsObjectMeta, só até mask_params
    _fields_ = [("_a", ctypes.c_byte * 52), ("class_id", ctypes.c_int), ("_b", ctypes.c_byte * 40),
                ("confidence", ctypes.c_float), ("_c", ctypes.c_byte * 4), ("rect_params", RectParams),
                ("mask_params", MaskParams)]


@dataclass(frozen=True)
class InfoFrame:
    frame_num: int
    buf_pts_ns: int  # PTS do buffer ao entrar no nvstreammux (o da captura); o mux regrava o do lote
    ntp_ns: int      # relógio de parede na chegada ao mux, não na captura
    largura: int
    altura: int


def le_frame_unico(endereco_lote: int | None) -> InfoFrame | None:
    """Frame meta de um lote com exatamente 1 frame (batch-size=1); None se não for o caso."""
    fm = _frame_unico(endereco_lote)
    if fm is None:
        return None
    return InfoFrame(fm.frame_num, fm.buf_pts, fm.ntp_timestamp, fm.source_frame_width, fm.source_frame_height)


@dataclass(frozen=True)
class FrameDoLote:
    fonte: int       # pad_index: entrada sink_N do nvstreammux
    buf_pts_ns: int
    n_objetos: int


def le_frames_lote(endereco_lote: int | None) -> list[FrameDoLote]:
    """Todos os frames de um lote (várias fontes); lista vazia se não houver meta."""
    if not endereco_lote:
        return []
    saida = []
    no_end = BatchMeta.from_address(endereco_lote).frame_meta_list
    while no_end:
        no = GList.from_address(no_end)
        if no.data:
            fm = FrameMeta.from_address(no.data)
            saida.append(FrameDoLote(fm.pad_index, fm.buf_pts, fm.num_obj_meta))
        no_end = no.next
    return saida


def _frame_unico(endereco_lote: int | None) -> FrameMeta | None:
    if not endereco_lote:
        return None
    lote = BatchMeta.from_address(endereco_lote)
    if lote.num_frames_in_batch != 1 or not lote.frame_meta_list:
        return None
    no = GList.from_address(lote.frame_meta_list)
    return FrameMeta.from_address(no.data) if no.data else None


def keypoints_rede_para_imagem(kp: np.ndarray, rede_wh: tuple[int, int],
                               mux_wh: tuple[int, int]) -> np.ndarray:
    """Pontos na entrada da rede (letterbox simétrico: maintain-aspect-ratio=1, symmetric-padding=1)
    -> pixels do frame do nvstreammux. Mesma conta do deepstream.c do DeepStream-Yolo-Pose."""
    ganho = min(rede_wh[0] / mux_wh[0], rede_wh[1] / mux_wh[1])
    faixa_x = (rede_wh[0] - mux_wh[0] * ganho) / 2
    faixa_y = (rede_wh[1] - mux_wh[1] * ganho) / 2
    saida = kp.astype(np.float32, copy=True)
    saida[..., 0] = (kp[..., 0] - faixa_x) / ganho
    saida[..., 1] = (kp[..., 1] - faixa_y) / ganho
    return saida


def le_caixas(endereco_lote: int | None) -> tuple[np.ndarray, np.ndarray] | None:
    """(caixas n×[x, y, largura, altura] em pixels do frame do mux, confiança n) dos objetos do único frame do lote; None se o lote
    não tiver exatamente 1 frame. Avaliação só do detector."""
    fm = _frame_unico(endereco_lote)
    if fm is None:
        return None
    caixas, confs = [], []
    no_end = fm.obj_meta_list
    while no_end:
        no = GList.from_address(no_end)
        obj = ObjectMeta.from_address(no.data)
        r = obj.rect_params
        caixas.append((r.left, r.top, r.width, r.height))
        confs.append(obj.confidence)
        no_end = no.next
    return np.asarray(caixas, np.float32).reshape(-1, 4), np.asarray(confs, np.float32)


def le_poses(endereco_lote: int | None, mux_wh: tuple[int, int],
             n_kp: int = 17) -> tuple[np.ndarray, np.ndarray] | None:
    """(keypoints n×17×[x, y, conf] em pixels do frame do mux, confiança de cada pessoa n), no
    formato do extrai_pose do Ultralytics. None se o lote não tiver exatamente 1 frame. O parser do
    DeepStream-Yolo-Pose grava os pontos em mask_params, na escala da entrada da rede."""
    fm = _frame_unico(endereco_lote)
    if fm is None:
        return None
    kps, confs = [], []
    no_end = fm.obj_meta_list
    while no_end:
        no = GList.from_address(no_end)
        obj = ObjectMeta.from_address(no.data)
        mp = obj.mask_params
        n = mp.size // ctypes.sizeof(ctypes.c_float)
        if not mp.data or n != 3 * n_kp:
            raise RuntimeError(f"objeto sem keypoints ou com {n} floats (esperado {3 * n_kp}): "
                               "a config do nvinfer precisa de output-instance-mask=1")
        dados = np.ctypeslib.as_array((ctypes.c_float * n).from_address(mp.data)).reshape(n_kp, 3)
        kps.append(keypoints_rede_para_imagem(dados, (mp.width, mp.height), mux_wh))
        confs.append(obj.confidence)
        no_end = no.next
    if not kps:
        return np.zeros((0, n_kp, 3), np.float32), np.zeros((0,), np.float32)
    return np.stack(kps), np.asarray(confs, np.float32)


# ViTPose no nvinfer secundário (output-tensor-meta=1). Posições calculadas dos cabeçalhos do DeepStream 7.1 e
# conferidas na Jetson com tools/diag_offsets_tensor.c.
OBJ_USER_META_LIST = 472          # offsetof(NvDsObjectMeta, obj_user_meta_list)
TENSOR_OUTPUT_META = 12           # NVDSINFER_TENSOR_OUTPUT_META
TIPO_FLOAT, TIPO_HALF = 0, 1      # NvDsInferDataType


class UserMeta(ctypes.Structure):
    _fields_ = [("base_meta", BaseMeta), ("user_meta_data", ctypes.c_void_p)]


class InferDims(ctypes.Structure):
    _fields_ = [("numDims", ctypes.c_uint), ("d", ctypes.c_uint * 8), ("numElements", ctypes.c_uint)]


class LayerInfo(ctypes.Structure):  # NvDsInferLayerInfo (72 bytes)
    _fields_ = [("dataType", ctypes.c_int), ("inferDims", InferDims), ("bindingIndex", ctypes.c_int),
                ("layerName", ctypes.c_char_p), ("buffer", ctypes.c_void_p), ("isInput", ctypes.c_int)]


class TensorMeta(ctypes.Structure):  # NvDsInferTensorMeta, só até out_buf_ptrs_dev
    _fields_ = [("unique_id", ctypes.c_uint), ("num_output_layers", ctypes.c_uint),
                ("output_layers_info", ctypes.c_void_p), ("out_buf_ptrs_host", ctypes.c_void_p),
                ("out_buf_ptrs_dev", ctypes.c_void_p)]


def le_tensor_objeto(endereco_obj: int, gie: int) -> np.ndarray | None:
    """Primeira camada de saída do nvinfer `gie` presa ao objeto (cópia em float32, com as dimensões da camada, sem o
    lote); None se o objeto não tiver esse tensor (ex.: pequeno demais para o secundário)."""
    no_end = ctypes.c_void_p.from_address(endereco_obj + OBJ_USER_META_LIST).value
    while no_end:
        no = GList.from_address(no_end)
        um = UserMeta.from_address(no.data) if no.data else None
        if um is not None and um.base_meta.meta_type == TENSOR_OUTPUT_META and um.user_meta_data:
            tm = TensorMeta.from_address(um.user_meta_data)
            if tm.unique_id == gie and tm.num_output_layers >= 1 and tm.out_buf_ptrs_host:
                camada = LayerInfo.from_address(tm.output_layers_info)
                dims = tuple(camada.inferDims.d[:camada.inferDims.numDims])
                n = int(np.prod(dims))
                dado = ctypes.c_void_p.from_address(tm.out_buf_ptrs_host).value
                if camada.dataType == TIPO_HALF:
                    arr = np.ctypeslib.as_array((ctypes.c_uint16 * n).from_address(dado)).view(np.float16)
                elif camada.dataType == TIPO_FLOAT:
                    arr = np.ctypeslib.as_array((ctypes.c_float * n).from_address(dado))
                else:
                    raise RuntimeError(f"tipo de tensor inesperado: {camada.dataType}")
                return arr.astype(np.float32).reshape(dims)
        no_end = no.next
    return None


def le_poses_vitpose(endereco_lote: int | None, gie: int = 2, udp: bool = False,
                     n_kp: int = 17) -> tuple[np.ndarray, np.ndarray] | None:
    """Como le_poses, para detector + ViTPose: keypoints de cada objeto a partir dos heatmaps do nvinfer `gie`, na caixa
    do objeto (em pixels do frame do mux); confiança da pessoa = a do detector. Objetos sem heatmap ficam de fora."""
    from jetpose.pose.heatmaps import keypoints_de_heatmaps

    fm = _frame_unico(endereco_lote)
    if fm is None:
        return None
    kps, confs = [], []
    no_end = fm.obj_meta_list
    while no_end:
        no = GList.from_address(no_end)
        obj = ObjectMeta.from_address(no.data)
        hm = le_tensor_objeto(no.data, gie)
        if hm is not None:
            if hm.shape[0] != n_kp:
                raise RuntimeError(f"heatmaps com forma {hm.shape} (esperado {n_kp}×H×W)")
            r = obj.rect_params
            kps.append(keypoints_de_heatmaps(hm, (r.left, r.top, r.width, r.height), udp))
            confs.append(obj.confidence)
        no_end = no.next
    if not kps:
        return np.zeros((0, n_kp, 3), np.float32), np.zeros((0,), np.float32)
    return np.stack(kps), np.asarray(confs, np.float32)


def carrega_biblioteca(caminho: str = BIBLIOTECA) -> Any:  # VALIDAR-JETSON
    lib = ctypes.CDLL(caminho)
    lib.gst_buffer_get_nvds_batch_meta.restype = ctypes.c_void_p
    lib.gst_buffer_get_nvds_batch_meta.argtypes = [ctypes.c_void_p]
    return lib


def endereco_lote(lib: Any, buf: Any) -> int | None:
    """Ponteiro do NvDsBatchMeta do buffer. hash() de um Gst.Buffer do PyGObject é o ponteiro do
    GstBuffer (o mesmo que o pyds usa)."""
    return lib.gst_buffer_get_nvds_batch_meta(ctypes.c_void_p(hash(buf)))
