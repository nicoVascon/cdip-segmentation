"""Qualitative YOLO + SAM 2 segmentation masks on the CVC-ClinicDB test set (paper Figure 20).

For each rate, a YOLO model finds the boxes on the test latents (``use_latRep``), the decoded images (``use_imgDom``) or
the original images; the boxes prompt SAM 2 and the union of the predicted masks is saved as
``<output_dir>/<id>_sam2_mask.png``. With ``plot_gt_bbxs`` SAM 2 is also prompted with the ground-truth boxes →
``<id>_sam2_gt_mask.png``. With ``use_latRep`` the SAM 2 ``patch_embed`` is replaced by a Domain Translator
(``arch_idx`` 1 = ProMIC, 0 = baseline) before the checkpoint is loaded. Predictions run under CUDA bfloat16 autocast
(as for the published figures).

The published masks were made with one predictor in one process, rates in the order 1.00, 0.75, 0.50, 0.25, 0.12 bpp
(the default ``rates``); with that order the output is identical to them. A rate run alone or in another order gives
slightly different masks for some images (state carried over within the process; the model weights are reloaded in
full for every rate).

Edit the variables under ``if __name__ == "__main__":`` (``model``: ``"ProMIC"`` or ``"Baseline"``) and run
``python -m cdip_segmentation.SAM2.Utils.get_visualizations`` (venv ``venv_SAM2_py3.8``). Checkpoints (model -> rate): SAM 2
``results_paths.figure_models_CVC_Seg``, YOLO ``results_paths.yolo_figure_models_CVC_Seg``. Output:
``${CDIP_RESULTS}/Segmentation/SAM2/results/Visualizations/CVC_ClinicDB_SAM2_<rate>bpp_<model><out_suffix>/``.
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Utils.results_paths import figure_models_CVC_Seg, yolo_figure_models_CVC_Seg
from ultralytics import YOLO
from ultralytics.utils import ops
from PIL import Image
import cv2
import glob
import os
import sys
import numpy as np
import torch

ORIG_IMG_SIZE = [288, 384, 3]  # CVC-ClinicDB image (H, W, C)
# DT_ARCH_IDX = {"ProMIC": 1, "Baseline": 8}  (previous numbering)
DT_ARCH_IDX = {"ProMIC": 1, "Baseline": 0}


def setup_device():
    """CUDA with bfloat16 autocast for the whole run (TF32 on Ampere and newer)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")
    if device.type == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    return device


def build_predictor(device):
    """SAM 2 Hiera-L (generic weights of the cdip-sam2 folder) wrapped in a ``SAM2ImagePredictor``."""
    sys.path.insert(0, (cdip_paths.YOLO_SAM2 + '/'))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    sam2_model = build_sam2("sam2_hiera_l.yaml", os.path.join(cdip_paths.YOLO_SAM2, "checkpoints/sam2_hiera_large.pt"),
                            device=device)
    return SAM2ImagePredictor(sam2_model)


def predict_mask(predictor, boxes_xyxy):
    """Union of the SAM 2 masks of the box prompts (``boxes_xyxy``: N x 4, image set on ``predictor``)."""
    if boxes_xyxy.shape[0] == 1:
        masks, _, _ = predictor.predict(point_coords=None, point_labels=None, box=boxes_xyxy[0][None, :],
                                        multimask_output=False)
        return masks[0]
    masks, _, _ = predictor.predict(point_coords=None, point_labels=None, box=boxes_xyxy.reshape(-1, 4),
                                    multimask_output=False)
    pred_mask = masks[0][0]
    for k in range(1, len(masks)):
        pred_mask = (pred_mask + masks[k][0]).clip(0, 1)
    return pred_mask


def main(config_dict, predictor, device):
    """Save the SAM 2 masks (YOLO box prompts, optionally ground-truth box prompts) of one model and rate."""
    checkpoint_add = config_dict["checkpoint_add"]
    use_latRep = config_dict.get("use_latRep", False)
    use_imgDom = config_dict.get("use_imgDom", False)
    SAM2_weights = config_dict.get("SAM2_weights", "")
    dt_arch_idx = config_dict.get("dt_arch_idx", 1)
    output_dir = config_dict.get("output_dir", "./results")
    bpp = config_dict.get("bpp", "100")
    plot_gt_bbxs = config_dict.get("plot_gt_bbxs", False)

    print("Configuration: ", config_dict)
    os.makedirs(output_dir, exist_ok=True)

    if use_latRep:
        from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator
        DT = DomainTranslator(in_channels=160,
                              out_channels=144,
                              input_size=(30, 40),
                              output_size=(256, 256),
                              arch_idx=dt_arch_idx).to(device)
        predictor.model.image_encoder.trunk.patch_embed = DT
    if SAM2_weights != "":
        predictor.model.load_state_dict(torch.load(SAM2_weights, map_location=device))
        print(f"SAM2 weights loaded from {SAM2_weights}")

    yolo_model = YOLO(checkpoint_add)
    print("YOLO model:", yolo_model)

    root_path = (cdip_paths.WORKSPACE + "/Segmentation/datasets/CVC-ClinicDB")
    if use_latRep:
        image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{bpp}bpp/LatRep/images/test/*.pt")
    elif use_imgDom:
        image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{bpp}bpp/ImgDom/images/test/*.png")
    else:
        image_list = glob.glob(root_path + "/CVC_clinicdb/CVC_clinicdb/valid/images/*.png")

    arr = len(image_list)
    for i in range(arr):
        image_name = image_list[i].split('/')[-1]
        if use_latRep or use_imgDom:
            image_name = image_name.split('_')[1] + '.png'

        # YOLO boxes
        if use_latRep:
            latRepCfg = {
                "enable": True,
                "orig_img_size": ORIG_IMG_SIZE,
                "Formatting": {
                    "Input_Prefix": "YHat_",
                    "Input_Suffix": "standard",
                    "Input_Format": "8bit_sRGB",
                    "Input_bpp": bpp,
                    "Input_Extension": "pt"
                },
                "load_PD_data": {
                    "enable": True,
                    "Formatting": {
                        "Input_Prefix": "VM_",
                        "Input_Suffix": "standard",
                        "Input_Format": "8bit_sRGB",
                        "Input_bpp": bpp,
                        "Input_Extension": "png"
                    }
                }
            }
            image = torch.load(image_list[i], map_location=torch.device('cpu'))[0]
            results = yolo_model.predict([image.numpy()], imgsz=640, conf=0.5, latRepCfg=latRepCfg)
        elif use_imgDom:
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5, latRepCfg={"orig_img_size": ORIG_IMG_SIZE})
        else:
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
        orig_hw = (ORIG_IMG_SIZE[0], ORIG_IMG_SIZE[1]) if (use_latRep or use_imgDom) else None

        boxes = results[0].boxes
        if boxes.shape[0] == 0:
            print(f"No boxes detected for {image_name}")
            continue

        # SAM 2 with the YOLO boxes
        if not use_latRep:
            image = np.array(image.convert("RGB"))
        predictor.set_image(image, orig_hw=orig_hw)
        pred_mask = predict_mask(predictor, boxes.cpu().numpy().xyxy)
        mask_save_path = os.path.join(output_dir, f"{image_name.split('.')[0]}_sam2_mask.png")
        cv2.imwrite(mask_save_path, (pred_mask * 255).astype(np.uint8))
        print(f"Saved SAM2 mask: {mask_save_path}")

        # SAM 2 with the ground-truth boxes (YOLO-format labels next to the images)
        if plot_gt_bbxs:
            ext = ".pt" if use_latRep else ".png"
            bboxes = np.loadtxt(image_list[i].replace("/images/", "/labels/").replace(ext, ".txt"), delimiter='\t')
            if bboxes.ndim == 1:
                bboxes = bboxes.reshape(1, -1)
            boxes_gt = ops.xywhn2xyxy(torch.from_numpy(bboxes[:, 1:]), w=ORIG_IMG_SIZE[1], h=ORIG_IMG_SIZE[0],
                                      padw=0, padh=0)
            predictor.set_image(image, orig_hw=orig_hw)
            pred_mask_gt = predict_mask(predictor, boxes_gt.cpu().numpy())
            mask_gt_save_path = os.path.join(output_dir, f"{image_name.split('.')[0]}_sam2_gt_mask.png")
            cv2.imwrite(mask_gt_save_path, (pred_mask_gt * 255).astype(np.uint8))
            print(f"Saved SAM2 GT mask: {mask_gt_save_path}")

        print(f"Processed [{i+1}/{arr}]: {image_name}")


if __name__ == "__main__":
    model = "ProMIC"                              # "ProMIC" or "Baseline"
    rates = ["100", "075", "050", "025", "012"]   # published order (one process; see the module docstring)
    plot_gt_bbxs = False                          # also save the masks prompted by the ground-truth boxes
    out_suffix = "_Check"                         # "" overwrites the published masks

    device = setup_device()
    predictor = build_predictor(device)
    for bpp in rates:
        weight_path = yolo_figure_models_CVC_Seg[model][bpp]
        my_config = {
            "checkpoint_add": weight_path,
            "use_latRep": True,
            "use_imgDom": False,
            "SAM2_weights": figure_models_CVC_Seg[model][bpp],
            "dt_arch_idx": DT_ARCH_IDX[model],
            "output_dir": (cdip_paths.RESULTS + "/Segmentation/SAM2/results/Visualizations/"
                           f"CVC_ClinicDB_SAM2_{bpp}bpp_{model}{out_suffix}"),
            "bpp": bpp,
            "plot_gt_bbxs": plot_gt_bbxs
        }
        print(f"Running main with bpp={bpp} and checkpoint={weight_path}")
        main(my_config, predictor, device)
