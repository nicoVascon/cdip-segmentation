"""Helpers shared by ``Train_SAM2_Main_Func.py`` (SAM 2 training, MFT) and ``Train_DT_Main_Func.py`` (GDTT).

Dataset and loaders, the box-prompted segmentation evaluation (mIoU / mDice), the Domain Translator (DT) set-up,
TensorBoard writers and the run set-up (seeds, device, dataset folders of the rate). Importing this module does not
import SAM 2: the callers build the SAM 2 models and pass them in.
"""
import json
import os
import random

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image
from ultralytics.utils import ops

import cdip_core.utils.Generic_Functions as gf
from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator


class LatRepImageDataset(torch.utils.data.Dataset):
    """Latents (``*.pt`` dicts, luma latent ``["model_y"]["y_hat"][0]``) or original images (``*.png``, with
    ``latRepCfg.use_OrigImgs``) of ``root_path``, with the decoded image, the ground-truth mask (``<id>.png`` in
    ``gt_root_path``) and the boxes (``labels/<name>.txt``, YOLO format, class column dropped).
    Item: ``{"latRep", "imgDom", "gt", "bboxes"}``."""

    def __init__(self, root_path, latRepCfg, transform=None, gt_root_path=None, bboxes=False):
        self.transform = transform
        self.latRep_paths = []
        self.imgDom_paths = []
        self.gt_paths = []
        self.bboxes_paths = []
        self.use_OrigImgs = latRepCfg.get("use_OrigImgs", False)
        ext = ".png" if self.use_OrigImgs else ".pt"

        for file_name in os.listdir(root_path):
            if file_name.endswith(ext):
                if self.use_OrigImgs:
                    self.imgDom_paths.append(os.path.join(root_path, file_name))
                else:
                    latRep_path = os.path.join(root_path, file_name)
                    # Decoded image of the same rate: .../LatRepYUV/...<latent prefix><id>...<ext> -> .../ImgDom/...
                    imgDom_path = str(latRep_path).replace("/LatRepYUV/", "/ImgDom/").replace(latRepCfg["Formatting"]["Input_Prefix"], latRepCfg["load_PD_data"]["Formatting"]["Input_Prefix"])
                    imgDom_path = imgDom_path.replace(latRepCfg["Formatting"]["Input_Extension"], latRepCfg["load_PD_data"]["Formatting"]["Input_Extension"])
                    self.latRep_paths.append(latRep_path)
                    self.imgDom_paths.append(imgDom_path)
                if gt_root_path is not None:
                    name_idx = 0 if self.use_OrigImgs else 1  # "<id>.png" / "YHat_<id>_..."
                    image_name = file_name.split('_')[name_idx] + '.png'
                    self.gt_paths.append(os.path.join(gt_root_path, image_name))
                if bboxes:
                    bboxes_path = str(os.path.join(root_path, file_name)).replace("/images/", "/labels/").replace(ext, ".txt")
                    if os.path.exists(bboxes_path):
                        self.bboxes_paths.append(bboxes_path)
                    else:
                        raise FileNotFoundError(f"BBoxes file not found: {bboxes_path}")

    def __len__(self):
        if self.use_OrigImgs:
            return len(self.imgDom_paths)
        return len(self.latRep_paths)

    def __getitem__(self, idx):
        out = {}
        if not self.use_OrigImgs:
            out["latRep"] = torch.load(self.latRep_paths[idx], map_location=torch.device('cpu'))["model_y"]["y_hat"][0]
        imgDom = np.array(Image.open(self.imgDom_paths[idx]).convert("RGB"))
        if self.transform:
            imgDom = self.transform(imgDom)
        else:
            imgDom = torch.from_numpy(imgDom).permute(2, 0, 1)  # (C, H, W)
        out["imgDom"] = imgDom
        if len(self.gt_paths) > 0:
            gt = cv2.imread(self.gt_paths[idx], cv2.IMREAD_GRAYSCALE) / 255
            out["gt"] = torch.from_numpy(gt)
        if len(self.bboxes_paths) > 0:
            bboxes = np.loadtxt(self.bboxes_paths[idx], delimiter='\t')
            if bboxes.ndim == 1:
                bboxes = bboxes.reshape(1, -1)
            out["bboxes"] = torch.from_numpy(bboxes[:, 1:])  # (num_boxes, 4): normalised x_center, y_center, w, h
        return out


def make_loader(dataset, batch_size, dl_seed, shuffle_if_seeded):
    """DataLoader with 8 workers. With ``dl_seed`` (``latRepCfg.DL_Seed``), the workers and the sampler generator are
    seeded with it and the data are shuffled if ``shuffle_if_seeded``; without it the data are not shuffled."""
    if dl_seed is None:
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8,
                                           pin_memory=True, drop_last=False)
    print("Using fixed seed for DataLoader workers: ", dl_seed)
    g = torch.Generator()
    g.manual_seed(dl_seed)

    def seed_worker(worker_id):
        random.seed(dl_seed)
        torch.manual_seed(dl_seed)
        torch.cuda.manual_seed(dl_seed)
        np.random.seed(dl_seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle_if_seeded, num_workers=8,
                                       pin_memory=True, drop_last=False, worker_init_fn=seed_worker, generator=g)


def intersectionAndUnion(imPred, imLab, numClass):
    """Pixel areas (histograms over classes 1..numClass) of the intersection, the union and the sum of two masks."""
    intersection = imPred * (imPred == imLab)
    (area_intersection, _) = np.histogram(intersection, bins=numClass, range=(1, numClass))
    (area_pred, _) = np.histogram(imPred, bins=numClass, range=(1, numClass))
    (area_lab, _) = np.histogram(imLab, bins=numClass, range=(1, numClass))
    area_union = area_pred + area_lab - area_intersection
    area_sum = area_pred + area_lab
    return (area_intersection, area_union, area_sum)


def build_domain_translator(model, config_dic):
    """Create the DT of ``latRepCfg.Domain_Translator`` (optional initial weights ``weights.model_y``) and put it in
    place of Hiera's ``patch_embed`` of the SAM 2 ``model`` (``latRepCfg.PD_PL.arch_idx`` 0, the only cut point)."""
    dt_cfg = config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]
    domain_translator = DomainTranslator(in_channels=dt_cfg["in_channels"],
                                         out_channels=dt_cfg["out_channels"],
                                         input_size=tuple(dt_cfg["input_size"]),
                                         output_size=tuple(dt_cfg["output_size"]),
                                         arch_idx=dt_cfg["arch_idx"],
                                         weights=dt_cfg["weights"]["model_y"]
                                         ).to(next(model.parameters()).device)
    check_pd_pl(config_dic)
    model.image_encoder.trunk.patch_embed = domain_translator
    print("Domain Translator: ", domain_translator)
    return domain_translator


def check_pd_pl(config_dic):
    """Only ``latRepCfg.PD_PL.arch_idx`` 0 is supported: the DT replaces Hiera's ``patch_embed``."""
    if config_dic["Dataset"]["latRepCfg"]["PD_PL"]["arch_idx"] != 0:
        raise ValueError("Only PD_PL.arch_idx 0 (DT in place of patch_embed) is supported.")


def evaluate_segmentation(predictor, config_dic, set_name, epoch, dl_seed):
    """mIoU and mDice of the SAM 2 ``predictor`` on split ``set_name``, with the label-file boxes as prompts (several
    boxes in one image: union of their masks); pixel intersection / union summed over the split. Input: the latents
    if ``latRepCfg.enable``, else the images. With ``General.Plot_Segmentation`` saves the first 10 masks to
    ``<output>/masks_plots/<split>/Epoch_<epoch>/``. ``dl_seed``: see ``make_loader`` (only the order changes).
    Returns ``{"mIoU", "mDice"}``."""
    inference_dataset = LatRepImageDataset(
        root_path=config_dic["Dataset"]["Directory"][set_name],
        latRepCfg=config_dic["Dataset"]["latRepCfg"],
        gt_root_path=config_dic["Dataset"]["Directory"]["masks"],
        bboxes=True
    )
    inference_loader = make_loader(inference_dataset, 1, dl_seed, shuffle_if_seeded=True)
    numClass = 1
    arr = len(inference_dataset)
    area_intersection = np.zeros((numClass, arr))
    area_union = np.zeros((numClass, arr))
    area_sum = np.zeros((numClass, arr))

    orig_img_size = config_dic["Dataset"]["latRepCfg"]["orig_img_size"]
    inference_dl_iter = enumerate(inference_loader)
    for i, batch in gf.progressbar(inference_dl_iter, "%s. \tEpoch %d: " % (set_name, epoch + 1), size=40, count=len(inference_loader)):
        image = batch["imgDom"][0].permute(1, 2, 0).numpy()  # (H, W, C)
        ground_truth = batch["gt"][0].numpy()
        boxes = ops.xywhn2xyxy(batch["bboxes"][0], w=orig_img_size[1], h=orig_img_size[0], padw=0, padh=0)
        boxes = boxes.cpu().numpy()  # (num_boxes, 4), pixels
        if config_dic["Dataset"]["latRepCfg"]["enable"]:
            predictor.set_image(batch["latRep"][0])
        else:
            predictor.set_image(image)
            predictor._orig_hw = [tuple(orig_img_size[:2])]
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes[None, :],
            multimask_output=False,
        )
        # one box: masks (1, H, W); several boxes: (num_boxes, 1, H, W) -> union of the masks
        pred_mask = masks.reshape(-1, *masks.shape[-2:]).max(axis=0)
        (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)

        if config_dic["General"]["Plot_Segmentation"] and i < 10:
            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.title(f'Main Image: {i}')
            plt.imshow(image)
            plt.subplot(1, 3, 2)
            plt.title('Ground Truth Mask')
            plt.imshow(ground_truth, cmap='gray')
            plt.subplot(1, 3, 3)
            plt.title('Predicted Mask')
            plt.imshow(pred_mask, cmap='gray')
            plots_dir = config_dic["Directories"]["output_dir"] + f'/masks_plots/{set_name}/Epoch_{epoch}/'
            os.makedirs(plots_dir, exist_ok=True)
            plt.savefig(f"{plots_dir}{i}.png")
            plt.close()

    IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
    Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
    print(f"Dataset = CVC_clinicdb2 | mIoU = {IoU} | mDice = {Dice}")
    results_dict = {
        "mIoU": IoU[0],
        "mDice": Dice[0]
    }
    print("Object Segmentation Assessment Results: ", results_dict)
    return results_dict


def open_tensorboard(config_dic):
    """With ``General.TensorBoard``: one torch ``SummaryWriter`` per split in
    ``<base_algorithm_dir>/Tensorboard/<Experiment_Name>/<split>``, stored in ``config_dic["TensorBoard"]``."""
    if config_dic["General"]["TensorBoard"]:
        from torch.utils.tensorboard import SummaryWriter  # imported here: slow (pulls in TensorFlow if installed)
        tensorBoardDir = config_dic["Directories"]["base_algorithm_dir"] + "/Tensorboard/" + config_dic["General"]["Experiment_Name"]
        os.makedirs(tensorBoardDir, exist_ok=True)
        config_dic["TensorBoard"] = {f"{set_name}_summary_writer": SummaryWriter(tensorBoardDir + '/' + set_name)
                                     for set_name in ["train", "val", "test"]}


def write_tensorboard(config_dic, average_meters, epoch):
    """Write the epoch averages ``average_meters[split][metric]`` (scalar tag = metric name)."""
    if config_dic["General"]["TensorBoard"]:
        for set_name in average_meters:
            writer = config_dic["TensorBoard"][set_name + "_summary_writer"]
            for metric in average_meters[set_name]:
                writer.add_scalar(metric, average_meters[set_name][metric].avg, epoch)
            writer.flush()


def close_tensorboard(config_dic):
    if config_dic["General"]["TensorBoard"]:
        for writer in config_dic["TensorBoard"].values():
            writer.close()


def print_dict_recursive(d, indent=0):
    for key, value in d.items():
        prefix = "\t" * indent
        if isinstance(value, dict):
            print(f"{prefix}{key} :")
            print_dict_recursive(value, indent + 1)
        else:
            print(f"{prefix}{key} : {value} \tType: {type(value)}")


def set_reproducibility(seed):
    """Deterministic cuDNN / cuBLAS settings (``warn_only``) and the Python, NumPy and torch seeds (``Dataset.Seed``)."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


def set_rate_directories(config_dic):
    """Replace ``/###bpp/`` in the train / val / test folders by the rate ``latRepCfg.Formatting.Input_bpp``
    (not for original images)."""
    if not config_dic["Dataset"]["latRepCfg"].get("use_OrigImgs", False):
        for split in ["train", "val", "test"]:
            config_dic["Dataset"]["Directory"][split] = config_dic["Dataset"]["Directory"][split].replace("/###bpp/", f'/{config_dic["Dataset"]["latRepCfg"]["Formatting"]["Input_bpp"]}bpp/')


def select_device(config_dic):
    """``cuda:<Hardware.GPU>`` (the last GPU if it does not exist; CPU without CUDA), stored in ``Hardware.Device``."""
    device_indx = config_dic["Hardware"]["GPU"]
    avail_devices_count = torch.cuda.device_count()
    actual_device_indx = device_indx if device_indx < avail_devices_count else avail_devices_count - 1
    device = torch.device("cuda:" + str(actual_device_indx) if torch.cuda.is_available() else "cpu")
    config_dic["Hardware"]["Device"] = device
    return device


def save_inference_results(config_dic, set_name, results_dict):
    """Write ``<output>/inference_<split>/inference_results.json``."""
    inference_output_dir = os.path.join(config_dic["Directories"]["output_dir"], "inference_" + set_name)
    output_file = os.path.join(inference_output_dir, "inference_results.json")
    os.makedirs(inference_output_dir, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results_dict, f, indent=4)
    print("Results saved in: ", output_file)
