from typing import Any

import lightning as pl
import numpy as np
import numba
import torch
import torch.nn as nn

import yaml
from einops import rearrange, repeat
from textgrid import PointTier

import modules.scheduler as scheduler_module
from modules.layer.backbone.unet import UNetBackbone
from modules.layer.backbone.conformer import ConformerBackbone
from modules.layer.backbone.convnext import ConvNeXtBackbone
from modules.layer.block.resnet_block import ResidualBasicBlock
from modules.layer.scaling.stride_conv import DownSampling, UpSampling
from modules.loss.BinaryEMDLoss import BinaryEMDLoss
from modules.loss.GHMLoss import CTCGHMLoss, GHMLoss, MultiLabelGHMLoss
from modules.utils.get_melspec import MelSpecExtractor
from modules.utils.load_wav import load_wav
from modules.utils.metrics import MeanIntersectionOverUnion, VlabelerEditRatio
from modules.utils.plot import plot_for_valid


@numba.jit
def forward_pass(
    T,
    S,
    prob_log,
    not_edge_prob_log,
    edge_prob_log,
    curr_ph_max_prob_log,
    dp,
    backtrack_s,
    ph_seq_id,
    prob3_pad_len,
):
    for t in range(1, T):
        # [t-1,s] -> [t,s]
        prob1 = dp[t - 1, :] + prob_log[t, :] + not_edge_prob_log[t]

        prob2 = np.empty(S, dtype=np.float32)
        prob2[0] = -np.inf
        for i in range(1, S):
            prob2[i] = (
                dp[t - 1, i - 1]
                + prob_log[t, i - 1]
                + edge_prob_log[t]
                + curr_ph_max_prob_log[i - 1] * (T / S)
            )

        # [t-1,s-2] -> [t,s]
        prob3 = np.empty(S, dtype=np.float32)
        for i in range(prob3_pad_len):
            prob3[i] = -np.inf
        for i in range(prob3_pad_len, S):
            if i - prob3_pad_len + 1 < S - 1 and ph_seq_id[i - prob3_pad_len + 1] != 0:
                prob3[i] = -np.inf
            else:
                prob3[i] = (
                    dp[t - 1, i - prob3_pad_len]
                    + prob_log[t, i - prob3_pad_len]
                    + edge_prob_log[t]
                    + curr_ph_max_prob_log[i - prob3_pad_len] * (T / S)
                )

        stacked_probs = np.empty((3, S), dtype=np.float32)
        for i in range(S):
            stacked_probs[0, i] = prob1[i]
            stacked_probs[1, i] = prob2[i]
            stacked_probs[2, i] = prob3[i]

        for i in range(S):
            max_idx = 0
            max_val = stacked_probs[0, i]
            for j in range(1, 3):
                if stacked_probs[j, i] > max_val:
                    max_val = stacked_probs[j, i]
                    max_idx = j
            dp[t, i] = max_val
            backtrack_s[t, i] = max_idx

        for i in range(S):
            if backtrack_s[t, i] == 0:
                curr_ph_max_prob_log[i] = max(curr_ph_max_prob_log[i], prob_log[t, i])
            elif backtrack_s[t, i] > 0:
                curr_ph_max_prob_log[i] = prob_log[t, i]

        for i in range(S):
            if ph_seq_id[i] == 0:
                curr_ph_max_prob_log[i] = 0

    return dp, backtrack_s, curr_ph_max_prob_log


class LitForcedAlignmentTask(pl.LightningModule):
    def __init__(
        self,
        vocab_text,
        model_config,
        melspec_config,
        optimizer_config,
        loss_config,
        data_augmentation_enabled,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.vocab = yaml.safe_load(vocab_text)

        # Select backbone based on config
        backbone_type = model_config.get("backbone_type", "UNet")
        if backbone_type == "Conformer":
            conformer_config = model_config.get("conformer_config", {})
            self.backbone = ConformerBackbone(
                input_dims=melspec_config["n_mels"],
                output_dims=model_config["hidden_dims"],
                hidden_dims=model_config.get("hidden_dims", 512),
                block=ResidualBasicBlock, 
                down_sampling=DownSampling, 
                up_sampling=UpSampling,
                # Use Conformer-specific downsampling if present, else fallback to global
                down_sampling_factor=conformer_config.get("downsample_factor", model_config.get("down_sampling_factor", 2)),
                down_sampling_times=conformer_config.get("downsample_times", model_config.get("down_sampling_times", 5)),
                channels_scaleup_factor=model_config.get("channels_scaleup_factor", 1.5),
                conformer_config=conformer_config,
            )
        elif backbone_type == "ConvNeXt":
            convnext_config = model_config.get("convnext_config", {})
            self.backbone = ConvNeXtBackbone(
                input_dims=melspec_config["n_mels"],
                output_dims=model_config["hidden_dims"],
                hidden_dims=model_config["hidden_dims"],
                down_sampling_factor=model_config.get("down_sampling_factor", 3),
                down_sampling_times=model_config.get("down_sampling_times", 7),
                channels_scaleup_factor=model_config.get("channels_scaleup_factor", 1.5),
                intermediate_dim_ratio=convnext_config.get("intermediate_dim_ratio", 4),
                kernel_size=convnext_config.get("kernel_size", 7),
                layer_scale_init_value=float(convnext_config.get("layer_scale_init_value", 1e-6)),
            )
        else:  # Default: UNet
            self.backbone = UNetBackbone(
                input_dims=melspec_config["n_mels"],
                output_dims=model_config["hidden_dims"],
                hidden_dims=model_config["hidden_dims"],
                block=ResidualBasicBlock,
                down_sampling=DownSampling,
                up_sampling=UpSampling,
                down_sampling_factor=model_config.get("down_sampling_factor", 3),
                down_sampling_times=model_config.get("down_sampling_times", 7),
                channels_scaleup_factor=model_config.get("channels_scaleup_factor", 1.5),
            )
        self.head = nn.Linear(
            model_config["hidden_dims"], self.vocab["<vocab_size>"] + 2
        )
        self.melspec_config = melspec_config  # Required for inference
        self.optimizer_config = optimizer_config

        self.pseudo_label_ratio = loss_config["function"]["pseudo_label_ratio"]
        self.pseudo_label_auto_theshold = 0.5

        self.losses_names = [
            "ph_frame_GHM_loss",
            "ph_edge_GHM_loss",
            "ph_edge_EMD_loss",
            "ph_edge_diff_loss",
            "ctc_GHM_loss",
            "consistency_loss",
            "pseudo_label_loss",
            "total_loss",
        ]
        self.losses_weights = []
        self.losses_schedulers = []
        
        total_steps = optimizer_config["total_steps"]
        # Unified ramp_up_steps for all scheduler-enabled losses
        ramp_up_steps = loss_config.get("ramp_up_steps", total_steps)
        
        losses_config = loss_config["losses"]
        target_keys = [
            "ph_frame_GHM",
            "ph_edge_GHM",
            "ph_edge_EMD",
            "ph_edge_diff",
            "ctc_GHM",
            "consistency",
            "pseudo_label",
        ]
        for key in target_keys:
            conf = losses_config[key]
            self.losses_weights.append(conf["weight"])
            if conf["scheduler"]:
                self.losses_schedulers.append(
                    scheduler_module.GaussianRampUpScheduler(
                        max_steps=total_steps,
                        end_steps=ramp_up_steps
                    )
                )
            else:
                self.losses_schedulers.append(scheduler_module.NoneScheduler())
        self.losses_weights = torch.tensor(self.losses_weights)
        self.data_augmentation_enabled = data_augmentation_enabled

        # loss function
        self.ph_frame_GHM_loss_fn = GHMLoss(
            self.vocab["<vocab_size>"],
            loss_config["function"]["num_bins"],
            loss_config["function"]["alpha"],
            loss_config["function"]["label_smoothing"],
        )
        self.pseudo_label_GHM_loss_fn = MultiLabelGHMLoss(
            self.vocab["<vocab_size>"],
            loss_config["function"]["num_bins"],
            loss_config["function"]["alpha"],
            loss_config["function"]["label_smoothing"],
        )
        self.ph_edge_GHM_loss_fn = MultiLabelGHMLoss(
            1,
            loss_config["function"]["num_bins"],
            loss_config["function"]["alpha"],
            label_smoothing=0.0,
        )
        self.EMD_loss_fn = BinaryEMDLoss()
        self.ph_edge_diff_GHM_loss_fn = MultiLabelGHMLoss(
            1,
            loss_config["function"]["num_bins"],
            loss_config["function"]["alpha"],
            label_smoothing=0.0,
        )
        self.MSE_loss_fn = nn.MSELoss()
        self.CTC_GHM_loss_fn = CTCGHMLoss(alpha=1 - 1e-3)

        # get_melspec
        self.get_melspec = None

        # validation_step_outputs
        self.validation_step_outputs = {"losses": []}
        
        # Alignment metrics for validation (only for full_label samples)
        self.alignment_metrics = {
            "MeanIoU": MeanIntersectionOverUnion(),
            "VlabelerEditRatio20ms": VlabelerEditRatio(move_tolerance=0.02),
            "VlabelerEditRatio50ms": VlabelerEditRatio(move_tolerance=0.05),
        }

        self.inference_mode = "force"

    def _ph_frame_to_point_tier(self, ph_frame, ph_seq_ids, frame_length):
        """
        Convert frame-level phoneme GT to PointTier format for VlabelerEditRatio.
        
        Requirements for VlabelerEditRatio:
        - First point must be at time 0
        - Last point must have empty mark ""
        
        Args:
            ph_frame: (T,) array of phoneme IDs for each frame
            ph_seq_ids: list of valid phoneme IDs in order
            frame_length: duration of each frame in seconds
        
        Returns:
            PointTier with phoneme boundaries
        """
        from textgrid import Point
        
        tier = PointTier(name="phones")
        T = len(ph_frame)
        
        # Find phoneme boundaries from ph_frame
        boundaries = []  # List of (time, phoneme_name)
        
        current_ph = ph_frame[0]
        current_start = 0
        
        for t in range(1, T):
            if ph_frame[t] != current_ph:
                # Found a boundary - record the previous phoneme
                ph_name = self.vocab.get(int(current_ph), "SP")
                boundaries.append((current_start * frame_length, ph_name))
                current_ph = ph_frame[t]
                current_start = t
        
        # Add last phoneme
        ph_name = self.vocab.get(int(current_ph), "SP")
        boundaries.append((current_start * frame_length, ph_name))
        
        # Add all boundaries to tier (including SP)
        for time, ph_name in boundaries:
            tier.addPoint(Point(time, ph_name))
        
        # Add end marker with empty mark
        tier.addPoint(Point(T * frame_length, ""))
        
        return tier

    def _intervals_to_point_tier(self, ph_seq, ph_intervals):
        """
        Convert phoneme intervals to PointTier format for VlabelerEditRatio.
        
        Requirements for VlabelerEditRatio:
        - First point must be at time 0
        - Last point must have empty mark ""
        
        Args:
            ph_seq: list of phoneme names
            ph_intervals: (N, 2) array of [start, end] times in SECONDS
        
        Returns:
            PointTier with phoneme boundaries
        """
        from textgrid import Point
        
        tier = PointTier(name="phones")
        
        if len(ph_seq) == 0 or len(ph_intervals) == 0:
            # Return minimal valid tier
            tier.addPoint(Point(0, "SP"))
            tier.addPoint(Point(0, ""))
            return tier
        
        # Add all phonemes (including SP)
        # Force first point to be at time 0 to satisfy VlabelerEditRatio requirements
        for i, (ph, interval) in enumerate(zip(ph_seq, ph_intervals)):
            time = 0.0 if i == 0 else interval[0]
            tier.addPoint(Point(time, ph))
        
        # Add end marker with empty mark
        tier.addPoint(Point(ph_intervals[-1][1], ""))
        
        return tier

    def load_pretrained(self, pretrained_model):
        self.backbone = pretrained_model.backbone
        if self.vocab["<vocab_size>"] == pretrained_model.vocab["<vocab_size>"]:
            self.head = pretrained_model.head
        else:
            self.head = nn.Linear(
                self.backbone.output_dims, self.vocab["<vocab_size>"] + 2
            )

    def on_validation_start(self):
        self.on_train_start()

    def on_train_start(self):
        # resume loss schedulers
        for scheduler in self.losses_schedulers:
            scheduler.resume(self.global_step)
        self.losses_weights = self.losses_weights.to(self.device)

    def _losses_schedulers_step(self):
        for scheduler in self.losses_schedulers:
            scheduler.step()

    def _losses_schedulers_call(self):
        return torch.tensor([scheduler() for scheduler in self.losses_schedulers]).to(
            self.device
        )

    def _decode(self, ph_seq_id, ph_prob_log, edge_prob):
        # ph_seq_id: (S)
        # ph_prob_log: (T, vocab_size)
        # edge_prob: (T,2)
        T = ph_prob_log.shape[0]
        S = len(ph_seq_id)

        prob_log = ph_prob_log[:, ph_seq_id]

        edge_prob_log = np.log(edge_prob + 1e-6).astype("float32")
        not_edge_prob_log = np.log(1 - edge_prob + 1e-6).astype("float32")

        # init
        curr_ph_max_prob_log = np.full(S, -np.inf)
        dp = np.full((T, S), -np.inf, dtype="float32")  # (T, S)
        backtrack_s = np.full_like(dp, -1, dtype="int32")
        # force mode: must start from SP or the first phoneme
        if self.inference_mode == "force":
            dp[0, 0] = prob_log[0, 0]
            curr_ph_max_prob_log[0] = prob_log[0, 0]
            if ph_seq_id[0] == 0 and prob_log.shape[-1] > 1:
                dp[0, 1] = prob_log[0, 1]
                curr_ph_max_prob_log[1] = prob_log[0, 1]
        # match mode: can start from any phoneme
        elif self.inference_mode == "match":
            for i, ph_id in enumerate(ph_seq_id):
                dp[0, i] = prob_log[0, i]
                curr_ph_max_prob_log[i] = prob_log[0, i]

        # forward
        prob3_pad_len = 2 if S >= 2 else 1
        dp, backtrack_s, curr_ph_max_prob_log = forward_pass(
            T,
            S,
            prob_log,
            not_edge_prob_log,
            edge_prob_log,
            curr_ph_max_prob_log,
            dp,
            backtrack_s,
            ph_seq_id,
            prob3_pad_len,
        )

        # backward
        ph_idx_seq = []
        ph_time_int = []
        frame_confidence = []
        # force mode: must end at the last phoneme or SP
        if self.inference_mode == "force":
            if S >= 2 and dp[-1, -2] > dp[-1, -1] and ph_seq_id[-1] == 0:
                s = S - 2
            else:
                s = S - 1
        # match mode: can end at any phoneme
        elif self.inference_mode == "match":
            s = np.argmax(dp[-1, :])
        else:
            raise ValueError("inference_mode must be 'force' or 'match'")

        for t in np.arange(T - 1, -1, -1):
            assert backtrack_s[t, s] >= 0 or t == 0
            frame_confidence.append(dp[t, s])
            if backtrack_s[t, s] != 0:
                ph_idx_seq.append(s)
                ph_time_int.append(t)
                s -= backtrack_s[t, s]
        ph_idx_seq.reverse()
        ph_time_int.reverse()
        frame_confidence.reverse()
        frame_confidence = np.exp(
            np.diff(
                np.pad(frame_confidence, (1, 0), "constant", constant_values=0.0), 1
            )
        )

        return (
            np.array(ph_idx_seq),
            np.array(ph_time_int),
            np.array(frame_confidence),
        )

    def _infer_once(
        self,
        melspec,
        wav_length,
        ph_seq,
        word_seq=None,
        ph_idx_to_word_idx=None,
        return_ctc=False,
        return_plot=False,
        gt_ph_seq=None,
        gt_ph_intervals=None,
    ):
        ph_seq_id = np.array([self.vocab[ph] for ph in ph_seq])
        ph_mask = np.zeros(self.vocab["<vocab_size>"])
        ph_mask[ph_seq_id] = 1
        ph_mask[0] = 1
        ph_mask = torch.from_numpy(ph_mask)
        if word_seq is None:
            word_seq = ph_seq
            ph_idx_to_word_idx = np.arange(len(ph_seq))

        # forward
        with torch.no_grad():
            (
                ph_frame_logits,  # (B, T, vocab_size)
                ph_edge_logits,  # (B, T)
                ctc_logits,  # (B, T, vocab_size)
            ) = self.forward(melspec.transpose(1, 2))
        if wav_length is not None:
            num_frames = int(
                (
                    (
                        wav_length
                        * self.melspec_config["scale_factor"]
                        * self.melspec_config["sample_rate"]
                        + 0.5
                    )
                )
                / self.melspec_config["hop_length"]
            )
            ph_frame_logits = ph_frame_logits[:, :num_frames, :]
            ph_edge_logits = ph_edge_logits[:, :num_frames]
            ctc_logits = ctc_logits[:, :num_frames, :]

        ph_mask = (
            ph_mask.to(torch.float32)
            .to(ph_frame_logits.device)
            .unsqueeze(0)
            .unsqueeze(0)
            .logical_not()
            * 1e9
        )
        ph_frame_pred = (
            torch.nn.functional.softmax(
                ph_frame_logits.float() - ph_mask.float(), dim=-1
            )
            .squeeze(0)
            .cpu()
            .numpy()
            .astype("float32")
        )
        ph_prob_log = (
            torch.log_softmax(ph_frame_logits.float() - ph_mask.float(), dim=-1)
            .squeeze(0)
            .cpu()
            .numpy()
            .astype("float32")
        )
        ph_edge_pred = (
            (torch.nn.functional.sigmoid(ph_edge_logits.float()) - 0.1) / 0.8
        ).clamp(0.0, 1.0)
        ph_edge_pred = ph_edge_pred.squeeze(0).cpu().numpy().astype("float32")
        ctc_logits = (
            ctc_logits.float().squeeze(0).cpu().numpy().astype("float32")
        )

        T, vocab_size = ph_frame_pred.shape

        # decode
        edge_diff = np.concatenate((np.diff(ph_edge_pred, axis=0), [0]), axis=0)
        edge_prob = (ph_edge_pred + np.concatenate(([0], ph_edge_pred[:-1]))).clip(0, 1)
        (
            ph_idx_seq,
            ph_time_int_pred,
            frame_confidence,
        ) = self._decode(
            ph_seq_id,
            ph_prob_log,
            edge_prob,
        )

        total_confidence = np.exp(np.mean(np.log(frame_confidence + 1e-6)) / 3)

        # postprocess
        frame_length = self.melspec_config["hop_length"] / (
            self.melspec_config["sample_rate"] * self.melspec_config["scale_factor"]
        )
        ph_time_fractional = (edge_diff[ph_time_int_pred] / 2).clip(-0.5, 0.5)
        ph_time_pred = frame_length * (
            np.concatenate(
                [
                    ph_time_int_pred.astype("float32") + ph_time_fractional,
                    [T],
                ]
            )
        )
        ph_intervals = np.stack([ph_time_pred[:-1], ph_time_pred[1:]], axis=1)

        # Full sequence including SP (for alignment metrics)
        ph_seq_full = [ph_seq[idx] for idx in ph_idx_seq]
        ph_intervals_full = ph_intervals.copy()
        
        # Filtered sequence without SP (for visualization and output)
        ph_seq_pred = []
        ph_intervals_pred = []
        ph2words_pred = []  # Mapping from predicted phoneme idx to word idx
        word_seq_pred = []
        word_intervals_pred = []

        word_idx_last = -1
        word_output_idx = -1  # Index in word_seq_pred (output word list)
        for i, ph_idx in enumerate(ph_idx_seq):
            # ph_idx is used for indexing into ph_seq and ph_idx_to_word_idx
            if ph_seq[ph_idx] == "SP":
                continue
            ph_seq_pred.append(ph_seq[ph_idx])
            ph_intervals_pred.append(ph_intervals[i, :])

            word_idx = ph_idx_to_word_idx[ph_idx]
            if word_idx == word_idx_last:
                word_intervals_pred[-1][1] = ph_intervals[i, 1]
            else:
                word_seq_pred.append(word_seq[word_idx])
                word_intervals_pred.append([ph_intervals[i, 0], ph_intervals[i, 1]])
                word_idx_last = word_idx
                word_output_idx += 1
            
            ph2words_pred.append(word_output_idx)
            
        ph_seq_pred = np.array(ph_seq_pred)
        ph_intervals_pred = np.array(ph_intervals_pred).clip(min=0, max=None)
        word_seq_pred = np.array(word_seq_pred)
        word_intervals_pred = np.array(word_intervals_pred).clip(min=0, max=None)

        # ctc decode
        ctc = None
        if return_ctc:
            ctc = np.argmax(ctc_logits, axis=-1)
            ctc_index = np.concatenate([[0], ctc])
            ctc_index = (ctc_index[1:] != ctc_index[:-1]) * ctc != 0
            ctc = ctc[ctc_index]
            ctc = np.array([self.vocab[ph] for ph in ctc if ph != 0])

        fig = None
        ph_intervals_pred_int = (
            (ph_intervals_pred / frame_length).round().astype("int32")
        )
        if return_plot:
            ph_idx_frame = np.zeros(T).astype("int32")
            last_ph_idx = 0
            for ph_idx, ph_time in zip(ph_idx_seq, ph_time_int_pred):
                ph_idx_frame[ph_time] += ph_idx - last_ph_idx
                last_ph_idx = ph_idx
            ph_idx_frame = np.cumsum(ph_idx_frame)
            args = {
                "melspec": melspec.cpu().numpy(),
                "ph_seq": ph_seq_pred,
                "ph_intervals": ph_intervals_pred_int,
                "frame_confidence": frame_confidence,
                "ph_frame_prob": ph_frame_pred[:, ph_seq_id],
                "ph_frame_id_gt": ph_idx_frame,
                "edge_prob": edge_prob,
                "gt_ph_seq": gt_ph_seq,
                "gt_ph_intervals": gt_ph_intervals,
            }
            fig = plot_for_valid(**args)

        return (
            ph_seq_pred,
            ph_intervals_pred,
            word_seq_pred,
            word_intervals_pred,
            total_confidence,
            ctc,
            fig,
            ph_seq_full,  # Full sequence with SP for metrics
            ph_intervals_full,  # Full intervals with SP for metrics
            ph2words_pred,  # Mapping from predicted phoneme idx to output word idx
        )

    def set_inference_mode(self, mode):
        self.inference_mode = mode

    def on_predict_start(self):
        if self.get_melspec is None:
            self.get_melspec = MelSpecExtractor(**self.melspec_config)

    def predict_step(self, batch, batch_idx):
        try:
            wav_path, ph_seq, word_seq, ph_idx_to_word_idx = batch
            waveform = load_wav(
                wav_path, self.device, self.melspec_config["sample_rate"]
            )
            wav_length = waveform.shape[0] / self.melspec_config["sample_rate"]
            melspec = self.get_melspec(waveform).detach().unsqueeze(0)
            melspec = (melspec - melspec.mean()) / melspec.std()
            melspec = repeat(
                melspec, "B C T -> B C (T N)", N=self.melspec_config["scale_factor"]
            )

            (
                ph_seq,
                ph_intervals,
                word_seq,
                word_intervals,
                confidence,
                _,
                _,
                _,  # ph_seq_full
                _,  # ph_intervals_full
                ph2words,  # ph2words mapping
            ) = self._infer_once(
                melspec, wav_length, ph_seq, word_seq, ph_idx_to_word_idx, False, False
            )

            return (
                wav_path,
                wav_length,
                confidence,
                ph_seq,
                ph_intervals,
                word_seq,
                word_intervals,
                ph2words,
            )
        except Exception as e:
            e.args += (f"{str(wav_path)}",)
            raise e

    def _get_full_label_loss(
        self,
        ph_frame_logits,
        ph_edge_logits,
        ph_frame_gt,
        ph_edge_gt,
        input_feature_lengths,
        ph_mask,
        valid,
    ):
        T = ph_frame_logits.shape[1]



        # calculate mask matrix
        # (B, T)
        mask = torch.arange(T).to(self.device)
        mask = repeat(mask, "T -> B T", B=ph_frame_logits.shape[0])
        mask = (mask < input_feature_lengths.unsqueeze(1)).to(ph_frame_logits.dtype)

        # ph_frame_loss

        ph_frame_GHM_loss = self.ph_frame_GHM_loss_fn(
            ph_frame_logits,
            ph_frame_gt,
            (mask.unsqueeze(-1) * ph_mask.unsqueeze(1)),
            valid,
        )

        # ph_edge loss
        # BCE_GHM loss
        ph_edge_GHM_loss = self.ph_edge_GHM_loss_fn(
            ph_edge_logits.unsqueeze(-1), ph_edge_gt.unsqueeze(-1), mask, valid
        )

        # EMD loss
        ph_edge_pred = torch.nn.functional.sigmoid(ph_edge_logits.float())
        ph_edge_EMD_loss = self.EMD_loss_fn(ph_edge_pred * mask, ph_edge_gt * mask)

        # diff loss
        ph_edge_diff_loss = self.ph_edge_diff_GHM_loss_fn(
            (torch.diff(ph_edge_logits, 1, dim=-1) + 1).unsqueeze(-1) / 2,
            (torch.diff(ph_edge_gt, 1, dim=-1) + 1).unsqueeze(-1) / 2,
            mask[:, 1:],
            valid,
        )
        return ph_frame_GHM_loss, ph_edge_GHM_loss, ph_edge_EMD_loss, ph_edge_diff_loss

    def _get_weak_label_loss(
        self,
        ctc_logits,
        ph_mask,
        ph_seq_gt,
        ph_seq_lengths_gt,
        input_feature_lengths,
        valid,
    ):
        ctc_logits = ctc_logits - ph_mask.unsqueeze(1).logical_not().float() * 1e9
        log_probs_pred = nn.functional.log_softmax(ctc_logits, dim=-1)
        # ctc loss
        log_probs_pred = rearrange(log_probs_pred, "B T C -> T B C")
        ctc_GHM_loss = self.CTC_GHM_loss_fn(
            log_probs_pred,
            ph_seq_gt,
            input_feature_lengths,
            ph_seq_lengths_gt,
            valid,
        )

        return ctc_GHM_loss

    def _get_consistency_loss(
        self, ph_frame_logits, ph_edge_logits, input_feature_lengths
    ):
        output_tensors = torch.cat(
            [ph_frame_logits, ph_edge_logits.unsqueeze(-1)], dim=-1
        )
        output_tensors = torch.nn.functional.sigmoid(output_tensors.float())
        B = output_tensors.shape[0]
        T = output_tensors.shape[1]

        # calculate mask matrix
        # (B//2, T, 1)
        mask = torch.arange(T).to(self.device)
        mask = repeat(mask, "T -> B T", B=B // 2)
        mask = (
            (mask < input_feature_lengths[: B // 2].unsqueeze(1))
            .to(torch.bool)
            .unsqueeze(-1)
        )

        # consistency loss
        consistency_loss = self.MSE_loss_fn(
            output_tensors[: B // 2, :, :] * mask,
            output_tensors[B // 2 :, :, :] * mask,
        )

        return consistency_loss

    def _get_pseudo_label_loss(self, ph_frame_logits, input_feature_lengths, valid):
        B = ph_frame_logits.shape[0]
        T = ph_frame_logits.shape[1]

        ph_edge_prob = torch.nn.functional.sigmoid(ph_frame_logits.float())

        pred1 = ph_edge_prob[: B // 2, :]
        pred2 = ph_edge_prob[B // 2 :, :]
        pseudo_label1 = (pred1 >= 0.5).float()
        pseudo_label2 = (pred2 >= 0.5).float()
        gradient_magnitude1 = torch.abs(pred1 - pseudo_label1)
        gradient_magnitude2 = torch.abs(pred2 - pseudo_label2)
        gradient_magnitude = (gradient_magnitude1 + gradient_magnitude2) / 2

        # calculate mask matrix
        # (B//2, T, 1)
        mask = torch.arange(T).to(self.device)
        mask = repeat(mask, "T -> B T", B=B // 2)
        mask = (
            (mask < input_feature_lengths[: B // 2].unsqueeze(1))
            .to(torch.bool)
            .unsqueeze(-1)
        )
        pseudo_label_mask = (  # (B//2, T)
            mask
            & (pseudo_label1 == pseudo_label2)
            & (gradient_magnitude < self.pseudo_label_auto_theshold)
        )

        if pseudo_label_mask.sum() / mask.sum() < self.pseudo_label_ratio:
            self.pseudo_label_auto_theshold += 0.005
        else:
            self.pseudo_label_auto_theshold -= 0.005

        if pseudo_label_mask.any():
            pseudo_label_loss = self.pseudo_label_GHM_loss_fn(
                ph_frame_logits,
                torch.cat([pseudo_label1, pseudo_label2], dim=0),
                torch.cat([pseudo_label_mask, pseudo_label_mask], dim=0),
                valid,
            )
        else:
            pseudo_label_loss = torch.tensor(0).to(self.device)

        return pseudo_label_loss

    def _get_loss(
        self,
        ph_frame_logits,  # (B, T, vocab_size)
        ph_edge_logits,  # (B, T)
        ctc_logits,  # (B, T, vocab_size)
        ph_frame_gt,  # (B, T)
        ph_edge_gt,  # (B, T)
        ph_seq_gt,  # (B S)
        ph_seq_lengths_gt,  # (B)
        ph_mask,  # (B vocab_size)
        input_feature_lengths,  # (B)
        label_type,  # (B)
        valid=False,
    ):
        full_label_idx = label_type >= 2
        weak_label_idx = label_type >= 1
        not_full_label_idx = label_type < 2
        ZERO = torch.tensor(0).to(self.device)

        if (full_label_idx).any():
            (
                ph_frame_GHM_loss,
                ph_edge_GHM_loss,
                ph_edge_EMD_loss,
                ph_edge_diff_loss,
            ) = self._get_full_label_loss(
                ph_frame_logits[full_label_idx, :, :],
                ph_edge_logits[full_label_idx, :],
                ph_frame_gt[full_label_idx, :],
                ph_edge_gt[full_label_idx, :],
                input_feature_lengths[full_label_idx],
                ph_mask[full_label_idx, :],
                valid,
            )
        else:
            ph_frame_GHM_loss = ph_edge_GHM_loss = ZERO
            ph_edge_EMD_loss = ph_edge_diff_loss = ZERO


        if (weak_label_idx).any():
            ctc_GHM_loss = ZERO
            ctc_GHM_loss = self._get_weak_label_loss(
                ctc_logits[weak_label_idx, :, :],
                ph_mask[weak_label_idx, :],
                ph_seq_gt[weak_label_idx, :],
                ph_seq_lengths_gt[weak_label_idx],
                input_feature_lengths[weak_label_idx],
                valid,
            )
        else:
            ctc_GHM_loss = ZERO

        if not valid and self.data_augmentation_enabled:
            consistency_loss = self._get_consistency_loss(
                ph_frame_logits, ph_edge_logits, input_feature_lengths
            )
            pseudo_label_loss = ZERO
        else:
            consistency_loss = ZERO
            pseudo_label_loss = ZERO

        losses = [
            ph_frame_GHM_loss,
            ph_edge_GHM_loss,
            ph_edge_EMD_loss,
            ph_edge_diff_loss,
            ctc_GHM_loss,
            consistency_loss,
            pseudo_label_loss,
        ]

        return losses

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        h = self.backbone(*args, **kwargs)
        logits = self.head(h)
        ph_frame_logits = logits[:, :, 2:]
        ph_edge_logits = logits[:, :, 0]
        ctc_logits = torch.cat([logits[:, :, [1]], logits[:, :, 3:]], dim=-1)
        return ph_frame_logits, ph_edge_logits, ctc_logits

    def training_step(self, batch, batch_idx):
        try:
            (
                input_feature,  # (B, n_mels, T)
                input_feature_lengths,  # (B)
                ph_seq,  # (B S)
                ph_seq_lengths,  # (B)
                ph_edge,  # (B, T)
                ph_frame,  # (B, T)
                ph_mask,  # (B vocab_size)
                label_type,  # (B)
            ) = batch

            (
                ph_frame_logits,  # (B, T, vocab_size)
                ph_edge_logits,  # (B, T)
                ctc_logits,  # (B, T, vocab_size)
            ) = self.forward(input_feature.transpose(1, 2))

            losses = self._get_loss(
                ph_frame_logits,
                ph_edge_logits,
                ctc_logits,
                ph_frame,
                ph_edge,
                ph_seq,
                ph_seq_lengths,
                ph_mask,
                input_feature_lengths,
                label_type,
                valid=False,
            )

            schedule_weight = self._losses_schedulers_call()
            self._losses_schedulers_step()
            total_loss = (
                torch.stack(losses) * self.losses_weights * schedule_weight
            ).sum()
            losses.append(total_loss)

            log_dict = {
                f"train_loss/{k}": v
                for k, v in zip(self.losses_names, losses)
                if v != 0
            }
            log_dict["scheduler/lr"] = self.trainer.optimizers[0].param_groups[0]["lr"]
            log_dict.update(
                {
                    f"scheduler/{k}": v
                    for k, v in zip(self.losses_names, schedule_weight)
                    if v != 1
                }
            )
            self.log_dict(log_dict)
            return total_loss
        except Exception as e:
            print(f"Error: {e}. skip this batch.")
            return torch.tensor(torch.nan).to(self.device)

    def validation_step(self, batch, batch_idx):
        # Limit the number of plots to avoid overwhelming TensorBoard
        MAX_PLOTS = 5
        should_plot = batch_idx < MAX_PLOTS
        
        (
            input_feature,  # (B, n_mels, T)
            input_feature_lengths,  # (B)
            ph_seq,  # (B S)
            ph_seq_lengths,  # (B)
            ph_edge,  # (B, T)
            ph_frame,  # (B, T)
            ph_mask,  # (B vocab_size)
            label_type,  # (B)
        ) = batch

        ph_seq_g2p = ["SP"]
        for ph in ph_seq.squeeze(0).cpu().numpy():
            if ph == 0:
                continue
            ph_seq_g2p.append(self.vocab[ph])
            ph_seq_g2p.append("SP")
        

        # Extract GT phoneme intervals from ph_frame for full_label samples
        is_full_label = label_type.squeeze(0).item() >= 2
        gt_ph_seq = None
        gt_ph_intervals = None
        
        if is_full_label and should_plot:
            try:
                # Get frame length for time conversion
                frame_length = self.melspec_config["hop_length"] / (
                    self.melspec_config["sample_rate"] * self.melspec_config["scale_factor"]
                )
                
                # Use ph_edge to detect boundaries (handles consecutive same phonemes)
                ph_frame_np = ph_frame.squeeze(0).cpu().numpy()
                ph_edge_np = ph_edge.squeeze(0).cpu().numpy()
                T = len(ph_frame_np)
                
                # Find boundary frames from ph_edge (threshold > 0.5)
                # Also include frames where ph_frame changes
                edge_threshold = 0.5
                boundaries = [0]  # Start with frame 0
                
                for t in range(1, T):
                    # Boundary if edge probability is high OR phoneme ID changes
                    is_edge = ph_edge_np[t] > edge_threshold
                    ph_changed = ph_frame_np[t] != ph_frame_np[t-1]
                    if is_edge or ph_changed:
                        boundaries.append(t)
                
                boundaries.append(T)  # End boundary
                
                # Remove duplicate boundaries and sort
                boundaries = sorted(set(boundaries))
                
                # Extract phoneme for each interval
                gt_ph_seq = []
                gt_ph_intervals = []
                
                for i in range(len(boundaries) - 1):
                    st, ed = boundaries[i], boundaries[i + 1]
                    if st >= ed:
                        continue
                    # Use the phoneme ID at the middle of the interval
                    mid = (st + ed) // 2
                    ph_id = int(ph_frame_np[mid])
                    ph_name = self.vocab.get(ph_id, "SP")
                    gt_ph_seq.append(ph_name)
                    gt_ph_intervals.append([st, ed])
                
                gt_ph_intervals = np.array(gt_ph_intervals) if gt_ph_intervals else np.array([])
            except Exception as e:
                gt_ph_seq = None
                gt_ph_intervals = None
        
        # Run inference to get predicted phoneme intervals
        result = self._infer_once(
            input_feature,
            None,
            ph_seq_g2p,
            None,
            None,
            return_ctc=True,
            return_plot=should_plot,
            gt_ph_seq=gt_ph_seq,
            gt_ph_intervals=gt_ph_intervals,
        )
        ph_seq_pred, ph_intervals_pred, _, _, _, ctc, fig, ph_seq_full, ph_intervals_full, _ = result
        

        # Log plots only for first MAX_PLOTS samples
        if should_plot:
            self.logger.experiment.add_text(
                f"valid/ctc_predict_{batch_idx}", " ".join(ctc), self.global_step
            )
            if fig is not None:
                self.logger.experiment.add_figure(
                    f"valid/plot_{batch_idx}", fig, self.global_step
                )

        # Calculate alignment metrics for full_label samples
        is_full_label = label_type.squeeze(0).item() >= 2
        if is_full_label and len(ph_seq_full) > 0 and len(ph_intervals_full) > 0:
            try:
                # Get frame length for time conversion
                frame_length = self.melspec_config["hop_length"] / (
                    self.melspec_config["sample_rate"] * self.melspec_config["scale_factor"]
                )
                
                # Convert ground truth ph_frame to PointTier
                ph_frame_np = ph_frame.squeeze(0).cpu().numpy()
                gt_tier = self._ph_frame_to_point_tier(
                    ph_frame_np, 
                    ph_seq.squeeze(0).cpu().numpy(),
                    frame_length
                )
                
                # Convert predicted intervals to PointTier
                pred_tier = self._intervals_to_point_tier(ph_seq_full, ph_intervals_full)
                
                # Update alignment metrics
                if len(pred_tier) >= 2 and len(gt_tier) >= 2:
                    for metric in self.alignment_metrics.values():
                        try:
                            metric.update(pred_tier, gt_tier)
                        except (AssertionError, Exception):
                            pass
            except Exception:
                pass

        (
            ph_frame_logits,  # (B, T, vocab_size)
            ph_edge_logits,  # (B, T)
            ctc_logits,  # (B, T, vocab_size)
        ) = self.forward(input_feature.transpose(1, 2))

        losses = self._get_loss(
            ph_frame_logits,
            ph_edge_logits,
            ctc_logits,
            ph_frame,
            ph_edge,
            ph_seq,
            ph_seq_lengths,
            ph_mask,
            input_feature_lengths,
            label_type,
            valid=True,
        )

        weights = self._losses_schedulers_call() * self.losses_weights
        total_loss = (torch.stack(losses) * weights).sum()
        losses.append(total_loss)
        losses = torch.stack(losses)

        self.validation_step_outputs["losses"].append(losses)

    def on_validation_epoch_end(self):
        losses = torch.stack(self.validation_step_outputs["losses"], dim=0)
        losses = (losses / ((losses > 0).sum(dim=0, keepdim=True) + 1e-6)).sum(dim=0)
        self.log_dict(
            {f"valid/{k}": v for k, v in zip(self.losses_names, losses) if v != 0}
        )
        
        # Log and reset alignment metrics
        for name, metric in self.alignment_metrics.items():
            try:
                value = metric.compute()
                if value is not None:
                    self.log(f"valid/alignment/{name}", value)
            except Exception:
                pass
            metric.reset()
        
        # Reset validation outputs
        self.validation_step_outputs = {"losses": []}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": self.backbone.parameters(),
                    "lr": self.optimizer_config["lr"]["backbone"],
                },
                {
                    "params": self.head.parameters(),
                    "lr": self.optimizer_config["lr"]["head"],
                },
            ],
            weight_decay=self.optimizer_config["weight_decay"],
        )
        
        # Use lr_warmup_steps for InverseSquareRootScheduler
        total_steps = self.optimizer_config["total_steps"]
        lr_warmup_steps = self.optimizer_config.get("lr_warmup_steps", int(total_steps * 0.3))
        
        scheduler = {
            "scheduler": scheduler_module.InverseSquareRootScheduler(
                optimizer,
                warmup_steps=lr_warmup_steps,
            ),
            "interval": "step",
        }

        for k, v in self.optimizer_config["freeze"].items():
            if v:
                getattr(self, k).requires_grad_(False)

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
