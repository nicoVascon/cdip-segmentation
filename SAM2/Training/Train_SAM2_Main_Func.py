"""Train and evaluate SAM 2 (Hiera-L) with box prompts for polyp segmentation on CVC-ClinicDB.

Input: the decoded (or original) images, or the JPEG AI luma latents through a Domain Translator (DT) that replaces
Hiera's ``patch_embed`` (ProMIC: ``Domain_Translator.arch_idx`` 1, baseline: 0). With ``Fine_Tuning.enable`` the
training is MFT: phase 1 with the Hiera trunk frozen (DT, prompt encoder and mask decoder trained), then phase 2 with
all parameters at ``SOLVER.2ndPhase_LR``. The prompts are the boxes of the YOLO-format label files. The best model of
the last phase is evaluated on train / val / test: mIoU and mDice (pixel intersection / union summed over the split),
written to ``<output>/<phase>/inference_<split>/inference_results.json``.

Run from the cdip-sam2 folder (``${CDIP_YOLO_SAM2}``; SAM 2 configs and weights are relative to it), e.g. with
``run_Train_SAM2_Main_Func.sh`` or ``python Train_SAM2_Main_Func.py --config cfgs/parameters_LatRep_Train.json
--Section.Key value``. ``main(config_dic)`` is also called by ``Train_SAM2_Optuna.py``.
"""
from cdip_core import paths as cdip_paths
import json
import os
import sys
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from yaml_config_override import add_arguments

import numpy as np
import pickle
import time

import cdip_core.utils.Generic_Functions as gf
from cdip_segmentation.SAM2.Training.common import (LatRepImageDataset, make_loader, build_domain_translator,
                                                    evaluate_segmentation, open_tensorboard, write_tensorboard,
                                                    close_tensorboard, print_dict_recursive, set_reproducibility,
                                                    set_rate_directories, select_device, save_inference_results)

sys.path.insert(0, (cdip_paths.YOLO_SAM2 + '/'))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from ultralytics.utils import ops


def load_domain_translator(new_model, weights, config_dic):
    """Install a DT in ``new_model`` (latent input only), then load a full SAM 2 state dict: ``weights`` is a path or
    a model whose state dict is copied."""
    if config_dic["Dataset"]["latRepCfg"]["enable"]:
        build_domain_translator(new_model, config_dic)
    if isinstance(weights, str):
        print("Loading Model Weights from: ", weights)
        new_model.load_state_dict(torch.load(weights))
    else:
        print("Loading Model Weights from the model")
        new_model.load_state_dict(weights.state_dict())


def object_segmentation_assessment(config_dic, model, set_stuff, set_name, epoch):
    """mIoU and mDice (``common.evaluate_segmentation``) of ``model`` (a SAM 2 model or the path of a full state
    dict), loaded into a new SAM 2 predictor, on split ``set_name``; updates ``set_stuff["AverageMeters"][set_name]``."""
    print("----------------- Object Segmentation Assessment -----------------")
    torch.use_deterministic_algorithms(False)
    sam2_model = build_sam2(config_dic["MODEL"]["cfg_file"], config_dic["MODEL"]["weights"], device=config_dic["Hardware"]["Device"])
    predictor = SAM2ImagePredictor(sam2_model)
    load_domain_translator(predictor.model, model, config_dic)

    results_dict = evaluate_segmentation(predictor, config_dic, set_name, epoch, config_dic["Dataset"]["latRepCfg"]["DL_Seed"])
    for metric in results_dict.keys():
        set_stuff["AverageMeters"][set_name][metric].update(results_dict[metric])

    torch.use_deterministic_algorithms(True, warn_only=True)


def train_model(predictor, train_dataset_name, valid_dataset_name, config_dic):
    """Train ``predictor.model`` on the train split (box prompts, loss = BCE(mask) + 0.05 * |IoU score - IoU|, AdamW,
    mixed precision), evaluating on val after each epoch. ``ReduceLROnPlateau`` steps on the val mDice, early stopping
    on -mDice saves the best full model to ``<output>/checkpoints/best_model.pt``. ``config_dic["all_params"]``: train
    all parameters, else only those with ``requires_grad``. Returns (history, best early-stopping value)."""
    open_tensorboard(config_dic)

    checkpoints_dir = config_dic["Directories"]["output_dir"] + '/checkpoints/'
    os.makedirs(checkpoints_dir, exist_ok=True)

    if config_dic["all_params"]:
        optimizer = torch.optim.AdamW(params=predictor.model.parameters(), lr=config_dic["SOLVER"]["BASE_LR"], weight_decay=4e-5)
    else:
        non_frozen_parameters = [p for p in predictor.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params=non_frozen_parameters, lr=config_dic["SOLVER"]["BASE_LR"], weight_decay=4e-5)
    scaler = torch.cuda.amp.GradScaler()  # mixed precision

    print("LR Scheduler: Min LR: Type: ", type(config_dic["ReduceLROnPlateau"]["min_lr"]), "Value: ", config_dic["ReduceLROnPlateau"]["min_lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode=config_dic["ReduceLROnPlateau"]["mode"], factor=config_dic["ReduceLROnPlateau"]["factor"], patience=config_dic["ReduceLROnPlateau"]["patience"],
                                  threshold=config_dic["ReduceLROnPlateau"]["threshold"], threshold_mode=config_dic["ReduceLROnPlateau"]["threshold_mode"],
                                  cooldown=config_dic["ReduceLROnPlateau"]["cooldown"], min_lr=config_dic["ReduceLROnPlateau"]["min_lr"], eps=config_dic["ReduceLROnPlateau"]["eps"])

    filepath = checkpoints_dir + 'best_model.pt'
    earlyStopping = gf.EarlyStopping(patience=config_dic["SOLVER"]["early_stopping"]["patience"], verbose=config_dic["SOLVER"]["early_stopping"]["verbose"],
                                     delta=config_dic["SOLVER"]["early_stopping"]["delta"], path=filepath, trace_func=print, rel_delta=True)

    device = next(predictor.model.parameters()).device

    metrics = ["loss", "mIoU", "mDice"]
    set_names = ["train", "val"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name}

    history = {set_name: {metric: [] for metric in metrics} for set_name in set_names}
    history["train"]["lr"] = []

    num_epochs = config_dic["SOLVER"]["epochs"]
    batch_size = config_dic["SOLVER"]["IMS_PER_BATCH"]

    train_dataset = LatRepImageDataset(
        root_path=config_dic["Dataset"]["Directory"]["train"],
        latRepCfg=config_dic["Dataset"]["latRepCfg"],
        gt_root_path=config_dic["Dataset"]["Directory"]["masks"],
        bboxes=True
    )
    train_loader = make_loader(train_dataset, batch_size, config_dic["Dataset"]["latRepCfg"]["DL_Seed"], shuffle_if_seeded=False)

    orig_img_size = config_dic["Dataset"]["latRepCfg"]["orig_img_size"]
    for epoch in range(num_epochs):
        train_dl_iter = enumerate(train_loader)

        avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
        avgMeters_dict["train"]["lr"] = gf.AverageMeter()  # learning rate, train only
        set_stuff = {"AverageMeters": avgMeters_dict,
                     "InferenceDatasets": inference_datasets}

        start = time.time()
        str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg))
        num_batches = len(train_loader)
        for i, batch in gf.progressbar(train_dl_iter, "Train\tEpoch %d: " % (epoch + 1), str_holder, 40, count=num_batches):
            with torch.amp.autocast('cuda'):  # mixed precision
                gt_mask = batch["gt"].to(torch.float32).to(device)

                optimizer.zero_grad()

                # image encoder (with the DT for latents)
                if config_dic["Dataset"]["latRepCfg"]["enable"]:
                    latReps = batch["latRep"].to(device)
                    predictor.set_image_batch(latReps)
                else:
                    images = [img.permute(1, 2, 0).numpy() for img in batch["imgDom"]]
                    predictor.set_image_batch(images)
                    predictor._orig_hw = [tuple(orig_img_size[:2])]

                # prompt encoding: one box per image
                boxes = batch["bboxes"]
                boxes = ops.xywhn2xyxy(boxes, w=orig_img_size[1], h=orig_img_size[0], padw=0, padh=0)
                input_box = boxes.cpu().numpy()
                mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    mask_logits=None,
                    normalize_coords=True)
                if unnorm_box is not None:
                    box_coords = unnorm_box.reshape(-1, 2, 2)
                    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=unnorm_box.device)
                    box_labels = box_labels.repeat(unnorm_box.size(0), 1)
                    concat_points = (box_coords, box_labels)
                sparse_embeddings, dense_embeddings = predictor.model.sam_prompt_encoder(points=concat_points, boxes=None, masks=None,)

                # mask decoder
                high_res_features = [feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]]
                low_res_masks, prd_scores, _, _ = predictor.model.sam_mask_decoder(image_embeddings=predictor._features["image_embed"],
                                                                                   image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
                                                                                   sparse_prompt_embeddings=sparse_embeddings,
                                                                                   dense_prompt_embeddings=dense_embeddings,
                                                                                   multimask_output=True,
                                                                                   repeat_image=False,
                                                                                   high_res_features=high_res_features,)
                prd_masks = predictor._transforms.postprocess_masks(low_res_masks, predictor._orig_hw[-1])  # to the image resolution

                # segmentation loss: binary cross-entropy of the first mask
                prd_mask = torch.sigmoid(prd_masks[:, 0])
                seg_loss = (-gt_mask * torch.log(prd_mask + 0.00001) - (1 - gt_mask) * torch.log((1 - prd_mask) + 0.00001)).mean()

                # score loss: predicted IoU score vs actual IoU
                inter = (gt_mask * (prd_mask > 0.5)).sum(1).sum(1)
                iou = inter / (gt_mask.sum(1).sum(1) + (prd_mask > 0.5).sum(1).sum(1) - inter)
                score_loss = torch.abs(prd_scores[:, 0] - iou).mean()
                loss = seg_loss + score_loss * 0.05

                predictor.model.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # train mIoU: running average (0.99 / 0.01) of the batch IoU, restarted each epoch
                if i == 0:
                    mean_iou = 0
                mean_iou = mean_iou * 0.99 + 0.01 * np.mean(iou.cpu().detach().numpy())
                set_stuff["AverageMeters"]["train"]["mIoU"].update(mean_iou)

                batch_loss = loss.item()
                if torch.isnan(loss):
                    import optuna
                    raise optuna.TrialPruned()

                set_stuff["AverageMeters"]["train"]["loss"].update(batch_loss)

                str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg)

        end = time.time()
        print("\nTrain Epoch Time: " + str(end - start))

        with torch.no_grad():
            for inference_dataset in set_stuff["InferenceDatasets"]:
                if inference_dataset == "train":
                    continue
                object_segmentation_assessment(config_dic, predictor.model, set_stuff, inference_dataset, epoch)

        val_loss = set_stuff["AverageMeters"]["val"]["mDice"].avg
        print("Scheduler Step. Validation Loss: " + str(val_loss))
        scheduler.step(val_loss)
        set_stuff["AverageMeters"]["train"]["lr"].update(optimizer.param_groups[0]["lr"])
        print("Current Lr: " + str(optimizer.param_groups[0]["lr"]))

        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                history[set_name][metric].append(set_stuff["AverageMeters"][set_name][metric].avg)

        write_tensorboard(config_dic, set_stuff["AverageMeters"], epoch)

        # Optuna pruning hook (only if General.Trial is set): reports the val "loss" meter
        if config_dic["General"].get("Trial") is not None:
            config_dic["General"]["Trial"].report(set_stuff["AverageMeters"]["val"]["loss"].avg, epoch)

        print(f"Epoch {epoch+1}/{num_epochs}:")
        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                print(f"\t{set_name} {metric}: {set_stuff['AverageMeters'][set_name][metric].avg}", end="")
            print("")

        # Early stopping and best model on the val mDice
        earlyStopping(-val_loss, predictor.model)

        if earlyStopping.early_stop:
            print("\nEarly stopping!!!")
            break

    close_tensorboard(config_dic)

    with open(config_dic["Directories"]["output_dir"] + '/history.pkl', 'wb') as f:
        pickle.dump(history, f)

    return history, earlyStopping.val_loss_min


def main(config_dic):
    """Seeds, output folder ``base_algorithm_dir + Experiment_Name`` (``config.json``), training if ``General.Train``
    (MFT phases with ``Fine_Tuning.enable``), then evaluation of ``<last phase>/checkpoints/best_model.pt`` on
    train / val / test. Returns ``{split: {"mIoU", "mDice"}}``."""
    print("Configuration Dictionary:")
    print_dict_recursive(config_dic)

    set_reproducibility(config_dic["Dataset"]["Seed"])

    train_dataset_name = "train"
    valid_dataset_name = "val"
    test_dataset_name = "test"

    # Output directory and config
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/"
    config_dic["Directories"]["output_dir"] = output_dir
    os.makedirs(output_dir, exist_ok=True)
    with open(output_dir + "config.json", 'w') as f:
        json.dump(config_dic, f, indent=4)

    set_rate_directories(config_dic)
    select_device(config_dic)

    if config_dic["General"]["Train"]:
        sam2_model = build_sam2(config_dic["MODEL"]["cfg_file"], config_dic["MODEL"]["weights"], device=config_dic["Hardware"]["Device"])
        predictor = SAM2ImagePredictor(sam2_model)
        if config_dic["Dataset"]["latRepCfg"]["enable"]:
            DT_model = build_domain_translator(predictor.model, config_dic)
            print("Domain Translator Model: ", DT_model)

        phase = "/phase_1/"
        exp_name = config_dic["General"]["Experiment_Name"]
        config_dic["General"]["Experiment_Name"] += phase
        config_dic["Directories"]["output_dir"] = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"]
        if config_dic["Fine_Tuning"]["enable"]:
            # MFT phase 1: Hiera trunk frozen; DT, prompt encoder and mask decoder trained
            predictor.model.sam_mask_decoder.train(True)
            predictor.model.sam_prompt_encoder.train(True)
            predictor.model.image_encoder.train(True)
            predictor.model.image_encoder.trunk.train(False)
            for param in predictor.model.image_encoder.trunk.parameters():
                param.requires_grad = False
            DT_model.train(True)
            for param in DT_model.parameters():
                param.requires_grad = True
            config_dic["all_params"] = False
            train_model(predictor, train_dataset_name, valid_dataset_name, config_dic)

            phase = "/phase_2/"
            config_dic["General"]["Experiment_Name"] = exp_name + phase
            config_dic["Directories"]["output_dir"] = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"]
            config_dic["SOLVER"]["BASE_LR"] = config_dic["SOLVER"]["2ndPhase_LR"]

        # Single phase, or MFT phase 2: all parameters
        predictor.model.sam_mask_decoder.train(True)
        predictor.model.sam_prompt_encoder.train(True)
        predictor.model.image_encoder.train(True)
        for param in predictor.model.image_encoder.trunk.parameters():
            param.requires_grad = True
        config_dic["all_params"] = True
        train_model(predictor, train_dataset_name, valid_dataset_name, config_dic)

    # Evaluation of the best model of the last phase
    metrics = ["mIoU", "mDice"]
    set_names = ["train", "val", "test"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name, "test": test_dataset_name}
    avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
    set_stuff = {"AverageMeters": avgMeters_dict,
                 "InferenceDatasets": inference_datasets}
    dt_checkpoint_path = config_dic["Directories"]["output_dir"] + "checkpoints/best_model.pt"

    results_out = {}
    print("------------------ Starting Inference ------------------")
    for inference_dataset in set_stuff["InferenceDatasets"]:
        object_segmentation_assessment(config_dic, dt_checkpoint_path, set_stuff, inference_dataset, 0)

        results_dict = {metric: set_stuff["AverageMeters"][inference_dataset][metric].avg for metric in set_stuff["AverageMeters"][inference_dataset]}
        results_out[inference_dataset] = results_dict
        save_inference_results(config_dic, inference_dataset, results_dict)

    return results_out


if __name__ == "__main__":
    config_dic = cdip_paths.expand(add_arguments())
    main(config_dic)
