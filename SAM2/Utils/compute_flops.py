"""Computational complexity (GMACs, parameters; ptflops) of SAM 2 and of the SAM 2 Domain Translators (CVC-ClinicDB).

Prints, for the SAM 2 of ``MODEL`` in ``config_path`` (Hiera-L) on a ``image_shape`` image: the image encoder, the mask
decoder with one random box prompt, their sum (the CV model), the Hiera ``patch_embed`` (the pixel-domain layers the DT
replaces) and the pruned model (CV model − ``patch_embed``); then each DT ``arch_idx`` of ``dt_arch_idx`` (0 = baseline,
1 = ProMIC) on a ``latent_shape`` latent (JPEG AI luma latent of the image: 160 channels, 1/16 resolution), built with
the ``Dataset.latRepCfg.Domain_Translator`` settings of the config.

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``).
"""
from cdip_core import paths as cdip_paths
import os
import sys
import torch
from ptflops import get_model_complexity_info
from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator


def complexity(model, shape, input_constructor=None):
    """(GMACs, parameters) of ``model`` for one input of ``shape`` (C, H, W), or for the keyword inputs returned by
    ``input_constructor``."""
    macs, params = get_model_complexity_info(model, shape, input_constructor=input_constructor, as_strings=False,
                                             print_per_layer_stat=False, verbose=False)
    return macs / 1e9, params


def build_sam2(config_dic, device):
    """``SAM2ImagePredictor`` of ``MODEL.cfg_file`` / ``MODEL.weights`` (a relative path is taken from the cdip-sam2 folder)."""
    sys.path.insert(0, cdip_paths.YOLO_SAM2 + "/")
    from sam2.build_sam import build_sam2 as _build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    weights = config_dic["MODEL"]["weights"]
    if not os.path.isabs(weights):
        weights = os.path.join(cdip_paths.YOLO_SAM2, weights)
    return SAM2ImagePredictor(_build_sam2(config_dic["MODEL"]["cfg_file"], weights, device=device))


def sam2_complexity(predictor, image_shape, device):
    """GMACs of the image encoder, mask decoder (one random box prompt) and Hiera ``patch_embed``."""
    model = predictor.model
    encoder, _ = complexity(model.image_encoder, image_shape)
    patch_embed, _ = complexity(model.image_encoder.trunk.patch_embed, image_shape)

    # Image features and one box prompt (labels 2, 3 = box corners) for the mask decoder
    predictor.set_image_batch([torch.rand(image_shape).permute(1, 2, 0).numpy()])
    box_coords = torch.randn((1, 2, 2), device=device)
    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=device)
    sparse_embeddings, dense_embeddings = model.sam_prompt_encoder(points=(box_coords, box_labels), boxes=None, masks=None)
    high_res_features = [feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]]
    decoder_inputs = {"image_embeddings": predictor._features["image_embed"],
                      "image_pe": model.sam_prompt_encoder.get_dense_pe(),
                      "sparse_prompt_embeddings": sparse_embeddings,
                      "dense_prompt_embeddings": dense_embeddings,
                      "multimask_output": True,
                      "repeat_image": False,
                      "high_res_features": high_res_features}
    decoder, _ = complexity(model.sam_mask_decoder, image_shape, input_constructor=lambda shape: decoder_inputs)
    return encoder, decoder, patch_embed


if __name__ == "__main__":
    config_path = cdip_paths.here(__file__, "../Training/cfgs/parameters_ImgDom_Train.json")
    device = "cuda:0"
    image_shape = (3, 480, 640)      # CVC-ClinicDB image
    latent_shape = (160, 30, 40)     # its JPEG AI luma latent
    # dt_arch_idx = [8, 1]  (previous numbering)
    dt_arch_idx = [0, 1]             # baseline, ProMIC (see SAM2/Models/DomainTranslator.py)

    config_dic = cdip_paths.load_config(config_path)
    with torch.no_grad():
        encoder, decoder, patch_embed = sam2_complexity(build_sam2(config_dic, device), image_shape, device)
        print(f"SAM 2 {image_shape}: image encoder {encoder:.2f}, mask decoder {decoder:.2f}, "
              f"CV model {encoder + decoder:.2f} GMACs")
        print(f"patch_embed: {patch_embed:.2f} GMACs; pruned model: {encoder + decoder - patch_embed:.2f} GMACs")

        dt_cfg = config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]
        for arch_idx in dt_arch_idx:
            dt = DomainTranslator(in_channels=dt_cfg["in_channels"], out_channels=dt_cfg["out_channels"],
                                  input_size=tuple(dt_cfg["input_size"]), output_size=tuple(dt_cfg["output_size"]),
                                  arch_idx=arch_idx).to(device).eval()
            gmacs, params = complexity(dt, latent_shape)
            print(f"DT arch_idx {arch_idx} {latent_shape}: {gmacs:.2f} GMACs, {params} parameters")
