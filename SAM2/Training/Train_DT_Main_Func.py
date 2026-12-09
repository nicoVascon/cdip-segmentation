"""GDTT (Guided Domain Translator Training) for SAM 2 (Hiera-L) on CVC-ClinicDB.

The Domain Translator (DT; ProMIC: ``Domain_Translator.arch_idx`` 1, baseline: 0) is trained alone, with the MSE
between ``DT(latent)`` and the output of the frozen Hiera ``patch_embed`` (the pixel-domain processing layers, PD-PL)
of the SAM 2 model ``MODEL.weights`` (the SAM 2 trained on the decoded images of the same rate), fed with the decoded
image (SAM 2 transforms, 1024 x 1024). After each epoch the DT is put into SAM 2 (``MODEL.weights``) and evaluated on
val with box prompts (mIoU, mDice); ``ReduceLROnPlateau`` and early stopping use the val mDice, and the best DT is
saved to ``<output>/checkpoints/best_model.pt`` (DT state dict). That DT is then evaluated on train / val / test:
``<output>/inference_<split>/inference_results.json`` with ``loss`` (MSE vs the PD-PL), ``mIoU`` and ``mDice``.

Run from the cdip-sam2 folder (``${CDIP_YOLO_SAM2}``), e.g. with ``run_Train_DT_Main_Func.sh`` or
``python Train_DT_Main_Func.py --config cfgs/parameters_SAM2_GDTT.json --Section.Key value``. ``main(config_dic)`` is
also called by ``Train_DT_Optuna.py``.
"""
from cdip_core import paths as cdip_paths
import json
import os
import sys
import time
import pickle

import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from matplotlib import pyplot as plt
from yaml_config_override import add_arguments

import cdip_core.utils.Generic_Functions as gf
from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator
from cdip_segmentation.SAM2.Training.common import (LatRepImageDataset, make_loader, build_domain_translator, check_pd_pl,
                                                    evaluate_segmentation, open_tensorboard, write_tensorboard,
                                                    close_tensorboard, print_dict_recursive, set_reproducibility,
                                                    set_rate_directories, select_device, save_inference_results)

sys.path.insert(0, (cdip_paths.YOLO_SAM2 + '/'))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.utils.transforms import SAM2Transforms


class PixelDomainProcessingLayers(nn.Module):
    """PD-PL: the frozen Hiera ``patch_embed`` of ``PD_model`` (``cfg_dict["arch_idx"]`` 0, the only cut point)."""

    def __init__(self, PD_model, cfg_dict={"arch_idx": 0}):
        super(PixelDomainProcessingLayers, self).__init__()
        if cfg_dict["arch_idx"] != 0:
            raise ValueError("Only PD_PL.arch_idx 0 (Hiera patch_embed) is supported.")
        self.PD_PL = PD_model.image_encoder.trunk.patch_embed
        self.PD_PL.eval()

    def forward(self, x):
        return self.PD_PL(x)


def sam2_image_dataset(config_dic, set_name):
    """Latents and decoded images of a split, the images with the SAM 2 transforms (1024 x 1024, normalised)."""
    sam2_transforms = SAM2Transforms(resolution=1024, mask_threshold=0.0, max_hole_area=0.0, max_sprinkle_area=0.0)
    return LatRepImageDataset(root_path=config_dic["Dataset"]["Directory"][set_name],
                              latRepCfg=config_dic["Dataset"]["latRepCfg"],
                              transform=sam2_transforms)


def load_domain_translator(model, domain_translator, config_dic):
    """Put a new DT into the SAM 2 ``model`` and load the DT state dict ``domain_translator`` (a path or a DT)."""
    DT_model = build_domain_translator(model, config_dic)
    if isinstance(domain_translator, str):
        print("Loading Domain Translator from: ", domain_translator)
        DT_model.load_state_dict(torch.load(domain_translator))
    else:
        print("Loading Domain Translator from the model")
        DT_model.load_state_dict(domain_translator.state_dict())
    return DT_model


def object_segmentation_assessment(config_dic, domain_translator, set_stuff, set_name, epoch):
    """mIoU and mDice (``common.evaluate_segmentation``) of SAM 2 ``MODEL.weights`` with the DT ``domain_translator``
    (a path or a DT) on split ``set_name``; updates ``set_stuff["AverageMeters"][set_name]``. Returns the DT inside
    that SAM 2."""
    print("----------------- Object Segmentation Assessment -----------------")
    torch.use_deterministic_algorithms(False)
    sam2_model = build_sam2(config_dic["MODEL"]["cfg_file"], config_dic["MODEL"]["weights"], device=config_dic["Hardware"]["Device"])
    predictor = SAM2ImagePredictor(sam2_model)
    DT_model = load_domain_translator(predictor.model, domain_translator, config_dic)

    results_dict = evaluate_segmentation(predictor, config_dic, set_name, epoch, dl_seed=None)
    for metric in results_dict.keys():
        set_stuff["AverageMeters"][set_name][metric].update(results_dict[metric])

    torch.use_deterministic_algorithms(True, warn_only=True)
    return DT_model


def activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, set_name, epoch=0):
    """MSE between the DT and the PD-PL outputs on split ``set_name`` (batch average, meter ``loss``)."""
    print("----------------- Activations Optimization Assessment -----------------")
    device = next(domain_translator.parameters()).device
    criterion = nn.MSELoss()
    domain_translator.eval()
    start = time.time()
    meters = set_stuff["AverageMeters"][set_name]
    str_holder = gf.Str_Holder("Batches. Loss: %e" % (meters["loss"].avg))
    inference_loader = make_loader(sam2_image_dataset(config_dic, set_name), config_dic["SOLVER"]["IMS_PER_BATCH"],
                                   None, shuffle_if_seeded=False)
    with torch.no_grad():
        for batch in gf.progressbar(iter(inference_loader), "%s. \tEpoch %d: " % (set_name, epoch + 1), str_holder, 40, count=len(inference_loader)):
            images = batch["imgDom"].to(device)
            latReps = batch["latRep"].to(device)
            pd_outputs = pd_model(images)
            cd_outputs = domain_translator(latReps)
            loss = criterion(cd_outputs.reshape(cd_outputs.shape[0], -1), pd_outputs.reshape(pd_outputs.shape[0], -1))
            meters["loss"].update(loss.item())
            str_holder.string = "Batches. Loss: %e" % (meters["loss"].avg)
    print(f"{set_name} Activation Optimization Assessment Time: {time.time() - start}")


def plot_pairs(config_dic, pd_input, cd_input, pd_activ, cd_activ, epoch):
    """Save the first image of a batch, the channel mean of its latent and the channel means of the PD-PL and DT
    outputs to ``<output>/pair_plots/pair_plots_epoch_<epoch>.png``."""
    pd_input_np = pd_input[0].detach().cpu()
    cd_input_np = cd_input[0].detach().cpu().numpy()
    pd_activ_np = pd_activ[0].float().detach().cpu().permute(2, 0, 1).numpy()
    cd_activ_np = cd_activ[0].float().detach().cpu().permute(2, 0, 1).numpy()

    # Undo the ImageNet normalisation of the SAM 2 transforms
    invTrans = transforms.Compose([transforms.Normalize(mean=[0., 0., 0.], std=[1/0.229, 1/0.224, 1/0.225]),
                                   transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
                                   ])
    pd_input_np = invTrans(pd_input_np).numpy().transpose(1, 2, 0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    plt.suptitle(f"Epoch {epoch} - PD vs CD Pairs", fontsize=16)
    axes[0, 0].imshow(pd_input_np)
    axes[0, 0].set_title("PD Input")
    axes[0, 1].imshow(np.mean(cd_input_np, axis=0))
    axes[0, 1].set_title("CD Input")
    axes[1, 0].imshow(np.mean(pd_activ_np, axis=0))
    axes[1, 0].set_title("PD Activations")
    axes[1, 1].imshow(np.mean(cd_activ_np, axis=0))
    axes[1, 1].set_title("CD Activations")
    plt.tight_layout()
    plots_dir = config_dic["Directories"]["output_dir"] + '/pair_plots/'
    os.makedirs(plots_dir, exist_ok=True)
    plt.savefig(f'{plots_dir}pair_plots_epoch_{epoch}.png')
    plt.close(fig)


def train_model(pd_model, domain_translator, train_dataset_name, valid_dataset_name, config_dic):
    """Train ``domain_translator`` with SGD (``BASE_LR``, ``MOMENTUM``) on MSE(DT(latent), PD-PL(decoded image)). After
    each epoch: segmentation and MSE on val; ``ReduceLROnPlateau`` steps on the val mDice, early stopping on -mDice
    saves the best DT to ``<output>/checkpoints/best_model.pt``. With ``General.Plot_Pairs`` saves pair plots every 40
    batches. Returns (history, best early-stopping value)."""
    open_tensorboard(config_dic)

    resultsDir = config_dic["Directories"]["output_dir"]
    checkpoints_dir = resultsDir + '/checkpoints/'
    os.makedirs(checkpoints_dir, exist_ok=True)

    criterion = nn.MSELoss()
    non_frozen_parameters = [p for p in domain_translator.parameters() if p.requires_grad]
    optimizer = optim.SGD(non_frozen_parameters, lr=config_dic["SOLVER"]["BASE_LR"], momentum=config_dic["SOLVER"]["MOMENTUM"])
    print("LR Scheduler: Min LR: Type: ", type(config_dic["ReduceLROnPlateau"]["min_lr"]), "Value: ", config_dic["ReduceLROnPlateau"]["min_lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode=config_dic["ReduceLROnPlateau"]["mode"], factor=config_dic["ReduceLROnPlateau"]["factor"], patience=config_dic["ReduceLROnPlateau"]["patience"],
                                  threshold=config_dic["ReduceLROnPlateau"]["threshold"], threshold_mode=config_dic["ReduceLROnPlateau"]["threshold_mode"],
                                  cooldown=config_dic["ReduceLROnPlateau"]["cooldown"], min_lr=config_dic["ReduceLROnPlateau"]["min_lr"], eps=config_dic["ReduceLROnPlateau"]["eps"])

    filepath = checkpoints_dir + 'best_model.pt'
    earlyStopping = gf.EarlyStopping(patience=config_dic["SOLVER"]["early_stopping"]["patience"], verbose=config_dic["SOLVER"]["early_stopping"]["verbose"],
                                     delta=config_dic["SOLVER"]["early_stopping"]["delta"], path=filepath, trace_func=print, rel_delta=config_dic["SOLVER"]["early_stopping"]["rel_delta"])

    device = next(domain_translator.parameters()).device

    metrics = ["loss", "mIoU", "mDice"]
    set_names = ["train", "val"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name}

    history = {set_name: {metric: [] for metric in metrics} for set_name in set_names}
    history["train"]["lr"] = []

    num_epochs = config_dic["SOLVER"]["epochs"]
    train_loader = make_loader(sam2_image_dataset(config_dic, "train"), config_dic["SOLVER"]["IMS_PER_BATCH"], None, shuffle_if_seeded=False)

    for epoch in range(num_epochs):
        train_dl_iter = enumerate(train_loader)

        avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
        avgMeters_dict["train"]["lr"] = gf.AverageMeter()  # learning rate, train only
        set_stuff = {"AverageMeters": avgMeters_dict,
                     "InferenceDatasets": inference_datasets}

        domain_translator.train()
        start = time.time()
        str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg))
        num_batches = len(train_loader)
        for i, batch in gf.progressbar(train_dl_iter, "Train\tEpoch %d: " % (epoch + 1), str_holder, 40, count=num_batches):
            images = batch["imgDom"].to(device)
            latReps = batch["latRep"].to(device)

            optimizer.zero_grad()
            with torch.no_grad():
                pd_outputs = pd_model(images)
            cd_outputs = domain_translator(latReps)

            if (i % 40 == 0) and config_dic["General"]["Plot_Pairs"]:
                plot_pairs(config_dic, images, latReps, pd_outputs, cd_outputs, epoch)

            loss = criterion(cd_outputs.reshape(cd_outputs.shape[0], -1), pd_outputs.reshape(pd_outputs.shape[0], -1))
            loss.backward()
            optimizer.step()

            batch_loss = loss.item()
            if torch.isnan(loss):
                import optuna
                raise optuna.TrialPruned()

            set_stuff["AverageMeters"]["train"]["loss"].update(batch_loss)
            str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg)

        print("\nTrain Epoch Time: " + str(time.time() - start))

        # Validation: segmentation with the current DT, then the MSE vs the PD-PL
        for inference_dataset in set_stuff["InferenceDatasets"]:
            if inference_dataset == "train":
                continue
            object_segmentation_assessment(config_dic, domain_translator, set_stuff, inference_dataset, epoch)
            activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, inference_dataset, epoch)

        val_loss = set_stuff["AverageMeters"]["val"]["mDice"].avg
        print("Scheduler Step. Validation Loss: " + str(val_loss))
        scheduler.step(val_loss)
        set_stuff["AverageMeters"]["train"]["lr"].update(optimizer.param_groups[0]["lr"])
        print("Current Lr: " + str(optimizer.param_groups[0]["lr"]))

        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                history[set_name][metric].append(set_stuff["AverageMeters"][set_name][metric].avg)

        write_tensorboard(config_dic, set_stuff["AverageMeters"], epoch)

        # Optuna pruning hook (only if General.Trial is set): reports the val MSE
        if config_dic["General"].get("Trial") is not None:
            config_dic["General"]["Trial"].report(set_stuff["AverageMeters"]["val"]["loss"].avg, epoch)

        print(f"Epoch {epoch+1}/{num_epochs}:")
        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                print(f"\t{set_name} {metric}: {set_stuff['AverageMeters'][set_name][metric].avg}", end="")
            print("")

        # Early stopping and best DT on the val mDice
        earlyStopping(-val_loss, domain_translator)
        if earlyStopping.early_stop:
            print("\nEarly stopping!!!")
            break

    close_tensorboard(config_dic)

    with open(resultsDir + '/history.pkl', 'wb') as f:
        pickle.dump(history, f)

    return history, earlyStopping.val_loss_min


def main(config_dic):
    """Seeds, dataset folders of the rate, output folder ``base_algorithm_dir + Experiment_Name`` (``config.json``),
    GDTT if ``General.Train``, then evaluation of ``checkpoints/best_model.pt`` on train / val / test.
    Returns ``{split: {"loss", "mIoU", "mDice"}}``."""
    print("Configuration Dictionary:")
    print_dict_recursive(config_dic)

    set_reproducibility(config_dic["Dataset"]["Seed"])

    train_dataset_name = "train"
    valid_dataset_name = "val"
    test_dataset_name = "test"

    set_rate_directories(config_dic)

    # Output directory and config
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/"
    config_dic["Directories"]["output_dir"] = output_dir
    os.makedirs(output_dir, exist_ok=True)
    with open(output_dir + "config.json", 'w') as f:
        json.dump(config_dic, f, indent=4)

    device = select_device(config_dic)

    # Pixel-domain model (SAM 2 trained on the decoded images of the rate) and its frozen PD-PL
    check_pd_pl(config_dic)
    model = build_sam2(config_dic["MODEL"]["cfg_file"], config_dic["MODEL"]["weights"], device=device)
    PD_L = PixelDomainProcessingLayers(model, cfg_dict=config_dic["Dataset"]["latRepCfg"]["PD_PL"])
    print("Pixel Domain Processing Layers (PD_L): ", PD_L)

    if config_dic["General"]["Train"]:
        dt_cfg = config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]
        DT_model = DomainTranslator(in_channels=dt_cfg["in_channels"],
                                    out_channels=dt_cfg["out_channels"],
                                    input_size=tuple(dt_cfg["input_size"]),
                                    output_size=tuple(dt_cfg["output_size"]),
                                    arch_idx=dt_cfg["arch_idx"],
                                    weights=dt_cfg["weights"]["model_y"],
                                    ).to(next(PD_L.parameters()).device)
        print("Domain Translator Model: ", DT_model)
        train_model(PD_L, DT_model, train_dataset_name, valid_dataset_name, config_dic)

    # Evaluation of the best DT
    metrics = ["loss", "mIoU", "mDice"]
    set_names = ["train", "val", "test"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name, "test": test_dataset_name}
    avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
    set_stuff = {"AverageMeters": avgMeters_dict,
                 "InferenceDatasets": inference_datasets}
    dt_checkpoint_path = output_dir + "checkpoints/best_model.pt"

    results_out = {}
    print("------------------ Starting Inference ------------------")
    for inference_dataset in set_stuff["InferenceDatasets"]:
        domain_translator = object_segmentation_assessment(config_dic, dt_checkpoint_path, set_stuff, inference_dataset, 0)
        activations_optimization_assessment(config_dic, domain_translator, PD_L, set_stuff, inference_dataset)

        results_dict = {metric: set_stuff["AverageMeters"][inference_dataset][metric].avg for metric in set_stuff["AverageMeters"][inference_dataset]}
        results_out[inference_dataset] = results_dict
        save_inference_results(config_dic, inference_dataset, results_dict)

    return results_out


if __name__ == "__main__":
    config_dic = cdip_paths.expand(add_arguments())
    main(config_dic)
    print("Script finished successfully!")
